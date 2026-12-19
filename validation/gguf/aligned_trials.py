"""Time whole groups of independent questions, including checkpoint preparation."""

import argparse
from functools import partial
import hashlib
import json
from pathlib import Path
from statistics import median

from .aligned import run_group, user_prompts
from .benchmark import digest, metal_hash, profile_flags, server
from .orders import measure, order_prompt


def prompts_for(request, case):
    if case == "events":
        document = (
            "Service performance snapshots from a staging deployment.\n"
            + "".join(
                f"Minute {i}: zone {i % 4}, requests {320 + (37 * i) % 213}, "
                f"latency {90 + (i * 5) % 23 + (230 if 47 <= i < 66 else 0)} ms, "
                f"failed {i % 3 + (15 if i % 11 == 0 else 0)}.\n"
                for i in range(126)
            )
        )
        return user_prompts(
            request,
            document,
            [
                "Draft a detailed incident report and investigation plan for the engineering team. "
                "Explain which signals agree, which do not, and what further data could "
                "distinguish a service issue from a monitoring problem. Include a timeline.",
                "Write a Python parser and unit tests for the snapshots.",
                "How would you choose alert thresholds and distinguish latency spikes from request failures?",
            ],
        )
    if case == "inventory":
        document = "Regional inventory\nID,site,volume,cost\n" + "".join(
            f"{i},warehouse_{i % 7},{(i * 137) % 199},{(i * 53) % 101}\n"
            for i in range(275)
        )
        return user_prompts(
            request,
            document,
            [
                "Describe volume patterns and potential stocking risks across sites.",
                "Propose a step-by-step audit of costs, including tests for data entry errors, "
                "outliers and duplicate records. Explain how to prioritize your findings.",
                "Write a Python program to summarize each site.",
            ],
        )
    return order_prompt(request, int(case), followups=True)


def identity(row):
    return row["tokens_sha256"], row["output_sha256"]


def summarize(controls, groups):
    if not controls or not groups or not controls[0]:
        raise ValueError("Need complete fresh and optimized groups")
    reference = controls[0]
    total = len(reference) * len(groups)
    matches = hits = primes = 0
    for cold in controls:
        if len(cold) != len(reference) or any(
            r["cache_n"] or identity(r) != identity(base)
            for r, base in zip(cold, reference)
        ):
            raise ValueError("Unstable fresh control")
    for group in groups:
        if len(group) != len(reference):
            raise ValueError("Missing question")
        for i, (item, base) in enumerate(zip(group, reference)):
            hot = item["answer"]
            if item.get("prime"):
                if i or hot["cache_n"]:
                    raise ValueError("Only the first question can be a fresh primer")
                primes += 1
            if (
                hot["prompt_n"] + hot["cache_n"] != base["prompt_n"]
                or hot["predicted_n"] != base["predicted_n"]
                or not 0 < hot["wall_s"] <= item["elapsed_s"] < float("inf")
            ):
                raise ValueError("Inconsistent prompt, generation or latency")
            matches += identity(hot) == identity(base)
            hits += hot["cache_n"] > 0
    fresh = median(sum(r["wall_s"] for r in g) for g in controls)
    used = median(sum(r["elapsed_s"] for r in g) for g in groups)
    return dict(
        matches=matches,
        hits=hits,
        primes=primes,
        total=total,
        fresh_s=fresh,
        group_s=used,
        followup_s=median(r["elapsed_s"] for g in groups for r in g[1:]),
        speedup=fresh / used if matches == hits + primes == total and hits else None,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("model", "server", "out"):
        parser.add_argument("--" + name, required=True, type=Path)
    parser.add_argument("--cpu-ple", action="store_true")
    parser.add_argument("--context", type=int, default=18432)
    parser.add_argument("--tokens", type=int, default=192)
    parser.add_argument(
        "--case", default="4096", help="Order prompt length, inventory or events"
    )
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument(
        "profiles",
        nargs="+",
        choices=[
            "micro",
            "logical",
            "ub1024",
            "mtp2+adaptive",
            "ub128",
            "ub256",
            "ub768",
            "chain",
            "mtp1",
            "mtp2+p75",
            "chain+mtp1",
            "chain+mtp2+p75",
            "chain+ub256",
            "chain+ub768",
        ],
    )
    args = parser.parse_args()
    if (
        len(set(args.profiles)) != len(args.profiles)
        or args.tokens < 2
        or args.repeats < 1
    ):
        parser.error(
            "Use unique profiles, positive repeats and at least two output tokens"
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    if args.out.exists():
        parser.error("Choose a new output file")
    record = dict(
        context=args.context,
        tokens=args.tokens,
        model=args.model.name,
        server_sha256=hashlib.sha256(args.server.read_bytes()).hexdigest(),
        metal_sha256=metal_hash(args.server),
        cpu_ple=args.cpu_ple,
        case=args.case,
        repeats=args.repeats,
        profiles={},
    )
    for mode in ["plain", *args.profiles]:
        profile = (
            "plain"
            if mode in ("logical", "micro", "chain")
            else mode.removeprefix("chain+")
        )
        options = profile_flags(profile)
        size = int(options[options.index("-ub") + 1]) if "-ub" in options else 512
        path = args.out.with_suffix(f".{mode}.log")
        with path.open("x") as log, server(args, profile, log) as (request, _):
            prompts = prompts_for(request, args.case)
            hashes = [digest(p) for p in prompts]
            if (
                max(map(len, prompts)) + args.tokens > args.context
                or len(set(hashes)) != len(prompts)
                or hashes != record.setdefault("inputs", hashes)
            ):
                raise ValueError("Input count, length or content changed")
            speculative = "--spec-type" in profile_flags(profile)
            generate = partial(measure, count=args.tokens, speculative=speculative)
            # A partial chat message can terminate immediately. Warm inventory
            # runs with a complete, independent question instead.
            warm = prompts[0][:128]
            if args.case in ("inventory", "events"):
                warm = user_prompts(
                    request, "Inventory", ["How can a shop audit its stock?"]
                )[0]
            generate(request, warm, count=16)
            if mode == "plain":
                record["controls"] = [
                    [generate(request, p) for p in prompts] for _ in range(args.repeats)
                ]
                print(
                    mode,
                    [round(r["wall_s"], 2) for r in record["controls"][0]],
                    flush=True,
                )
            else:
                groups = []
                for _ in range(args.repeats):
                    group = list(
                        run_group(
                            request,
                            prompts,
                            generate,
                            logical=mode == "logical",
                            microbatch=size,
                            chain=mode.startswith("chain"),
                        )
                    )
                    groups.append(group)
                    print(
                        mode,
                        [
                            (
                                r["restored"],
                                r["answer"]["cache_n"],
                                round(r["elapsed_s"], 2),
                            )
                            for r in group
                        ],
                        flush=True,
                    )
                summary = summarize(record["controls"], groups)
                print(mode, summary, flush=True)
                record["profiles"][mode] = dict(
                    options=profile_flags(profile),
                    groups=groups,
                    summary=summary,
                )
        args.out.write_text(json.dumps(record, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
