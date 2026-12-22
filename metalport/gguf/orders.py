"""Single-request GGUF prefill, time-to-first-token and decode measurements."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import median
import subprocess
from time import perf_counter

from .benchmark import digest, metal_hash, profile_flags, server


def source_prompt(request, text, length):
    """Use a real code excerpt at a fixed token budget, retaining the question."""
    marker = "CODE_EXCERPT_HERE"
    message = (
        "Read the following source code excerpt.\n"
        + marker
        + "\nExplain its purpose, trace the main control flow, and identify places where "
        "a developer should add tests. Give concrete examples from the excerpt."
    )
    template = request(
        "apply-template", dict(messages=[dict(role="user", content=message)])
    )["prompt"]
    left, right = template.split(marker)

    def encode(value, special):
        return request(
            "tokenize", dict(content=value, parse_special=special, add_special=False)
        )["tokens"]

    prefix, suffix = encode(left, True), encode(right, True)
    body = encode(text, False)
    budget = length - len(prefix) - len(suffix)
    if not 0 < budget <= len(body):
        raise ValueError("Need a longer source file or a different prompt length")
    return prefix + body[:budget] + suffix


def order_prompt(request, length, *, followups=False):
    """Size the data for the original task and reuse it across optional questions."""
    marker = "ORDER_DATA_HERE"
    question = (
        "Review these synthetic orders.\n"
        "id,region,category,units,amount,status\n"
        + marker
        + "\nIdentify patterns and potential anomalies. Write a detailed analysis "
        "with concrete examples from the rows and a step-by-step plan to investigate "
        "the findings. Include at least five recommendations with supporting evidence."
    )
    template = request(
        "apply-template", dict(messages=[dict(role="user", content=question)])
    )["prompt"]
    left, right = template.split(marker)

    def encode(text):
        return request(
            "tokenize", dict(content=text, parse_special=True, add_special=False)
        )["tokens"]

    prefix, suffix = encode(left), encode(right)
    rows = "".join(
        f"{i},region_{i % 7},item_{i % 19},{1 + (i * 13) % 35},{(i * 137) % 9973},"
        f"{'refund' if i % 17 == 0 else 'paid'}\n"
        for i in range(length // 10)
    )
    capacity = length - len(prefix) - len(suffix)
    data = encode(rows)
    if not 0 < capacity <= len(data):
        raise ValueError("Cannot fit the requested input length")
    shared = prefix + data[:capacity]
    if not followups:
        return shared + suffix
    tasks = [
        "Explain refunds and potential causes.",
        "Compare regions and product categories.",
        "Identify patterns and potential anomalies.",
    ]
    return [shared + encode(right.replace(tasks[-1], task)) for task in tasks]


def read_completion(response):
    first = None
    final = None
    pieces = []
    tokens = []
    for line in response:
        if not line.startswith(b"data:"):
            continue
        payload = line[5:].strip()
        if payload == b"[DONE]":
            break
        event = json.loads(payload)
        if "error" in event:
            raise RuntimeError(event["error"])
        if first is None and (event.get("tokens") or event.get("content")):
            first = perf_counter()
        ids = event.get("tokens", [])
        if not isinstance(ids, list) or any(type(i) is not int or i < 0 for i in ids):
            raise ValueError("Invalid token IDs in response")
        tokens.extend(ids)
        pieces.append(event.get("content", ""))
        if event.get("stop"):
            final = event
            break
    end = perf_counter()
    if first is None or not final or "timings" not in final:
        raise ValueError("Incomplete llama-server event stream")
    output = "".join(pieces)
    return first, end, final, hashlib.sha256(output.encode()).hexdigest(), tokens


def measure(request, prompt, count, *, speculative=False, reuse=False):
    params = dict(
        prompt=prompt,
        temperature=0,
        top_k=1,
        n_predict=count,
        seed=71,
        cache_prompt=reuse,
        stream=True,
        return_tokens=True,
    )
    start = perf_counter()
    first, end, last, sha, ids = request(
        "completion", params, read_stream=read_completion
    )
    t = last["timings"]
    draft = t.get("draft_n", 0)
    accepted = t.get("draft_n_accepted", 0)
    cached = t.get("cache_n", 0)
    if (
        last.get("truncated")
        or not 0 <= cached < len(prompt)
        or (cached and not reuse)
        or (draft and not speculative)
        or not 0 <= accepted <= draft
        or len(ids) != count
        or t["prompt_n"] + cached != len(prompt)
        or t["predicted_n"] != count
        or not start < first < end
        or not all(
            math.isfinite(t[key]) and t[key] > 0
            for key in (
                "prompt_ms",
                "predicted_ms",
                "prompt_per_second",
                "predicted_per_second",
            )
        )
    ):
        raise ValueError(f"Unexpected workload or timings: {t}")
    return dict(
        first_s=first - start,
        wall_s=end - start,
        output_sha256=sha,
        tokens_sha256=digest(ids),
        prompt_n=t["prompt_n"],
        predicted_n=t["predicted_n"],
        cache_n=cached,
        draft_n=draft,
        draft_n_accepted=accepted,
        prompt_ms=t["prompt_ms"],
        predicted_ms=t["predicted_ms"],
        prompt_tps=t["prompt_per_second"],
        decode_tps=t["predicted_per_second"],
    )


def summarize(rows):
    return {
        k: median(r[k] for r in rows)
        for k in ("prompt_tps", "decode_tps", "first_s", "wall_s")
    }


def paired_orders(request, length, count, context, repeats):
    """Every hit inherits a different task. Fresh controls prime the next pair."""
    prompts = order_prompt(request, length, followups=True)
    hashes = [digest(p) for p in prompts]
    if len(set(hashes)) != len(prompts) or max(map(len, prompts)) + count > context:
        raise ValueError("Need distinct prompts that fit in the context")
    prime = measure(request, prompts[-1], count)
    pairs = []
    for i in range(repeats):
        for key, prompt in zip(hashes, prompts):
            hot = measure(request, prompt, count, reuse=True)
            cold = measure(request, prompt, count)
            exact = all(cold[k] == hot[k] for k in ("tokens_sha256", "output_sha256"))
            pairs.append(
                dict(trial=i, input_sha256=key, fresh=cold, reused=hot, exact=exact)
            )
            print(
                length,
                key[:8],
                hot["cache_n"],
                cold["wall_s"],
                hot["wall_s"],
                exact,
                flush=True,
            )
    return dict(
        length=length,
        prime=prime,
        pairs=pairs,
        fresh=summarize([p["fresh"] for p in pairs]),
        reused=summarize([p["reused"] for p in pairs]),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", type=Path, required=True)
    p.add_argument("--server", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--cpu-ple", action="store_true")
    p.add_argument("--context", type=int, default=18432)
    p.add_argument("--lengths", nargs="+", type=int, default=[4096, 16384])
    p.add_argument("--tokens", type=int, default=192)
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument(
        "--source-file",
        type=Path,
        help="Benchmark an excerpt from a local UTF-8 code file instead of synthetic orders",
    )
    p.add_argument(
        "--followups",
        action="store_true",
        help="Pair different questions about the same orders with fresh controls",
    )
    p.add_argument(
        "--profile",
        default="plain",
        help="Validated llama.cpp settings from benchmark.py",
    )
    args = p.parse_args()
    if args.source_file and args.followups:
        p.error("Source benchmarks use fresh prompts only")
    source = args.source_file.read_text(encoding="utf-8") if args.source_file else None
    try:
        options = profile_flags(args.profile)
    except ValueError as exc:
        p.error(f"Invalid profile: {exc}")
    speculative = "--spec-type" in options
    if args.followups and (speculative or "nocp" in args.profile.split("+")):
        p.error("Follow-ups need checkpoints and use ordinary decoding")
    if (
        args.tokens < 2
        or min(args.lengths) <= 0
        or args.repeats <= 0
        or len(set(args.lengths)) != len(args.lengths)
        or max(args.lengths) + args.tokens > args.context
    ):
        p.error(
            "Use at least two output tokens, positive lengths and repeats, and fit each request into the context"
        )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    log_path = args.out.with_suffix(".log")
    if args.out == log_path or args.out.exists() or log_path.exists():
        p.error("Use a fresh output path")
    run_panel(args, source, options, log_path)


def run_panel(args, source, options, log_path):
    speculative = "--spec-type" in options
    info = subprocess.run(
        [str(args.server.resolve()), "--version"],
        check=True,
        capture_output=True,
        text=True,
    )
    result = dict(
        model=args.model.name,
        profile=args.profile,
        options=options,
        lengths=args.lengths,
        server=(info.stdout + info.stderr).strip(),
        server_sha256=hashlib.sha256(args.server.read_bytes()).hexdigest(),
        metal_sha256=metal_hash(args.server),
        context=args.context,
        cpu_ple=args.cpu_ple,
        greedy=True,
        followups=args.followups,
        tokens=args.tokens,
        repeats=args.repeats,
        panels=[],
    )
    if source is not None:
        result["source_sha256"] = hashlib.sha256(source.encode()).hexdigest()
    with (
        log_path.open("x") as log,
        server(args, args.profile, log) as (request, startup),
    ):
        result["startup_s"] = startup
        print("Ready", round(startup, 2), flush=True)
        for n in args.lengths:
            if args.followups:
                result["panels"].append(
                    paired_orders(request, n, args.tokens, args.context, args.repeats)
                )
                args.out.write_text(
                    json.dumps(result, indent=2, allow_nan=False) + "\n"
                )
                continue
            prompt = (
                order_prompt(request, n)
                if source is None
                else source_prompt(request, source, n)
            )
            warm = measure(request, prompt, args.tokens, speculative=speculative)
            print("Warm", n, warm, flush=True)
            rows = []
            for i in range(args.repeats):
                row = measure(request, prompt, args.tokens, speculative=speculative)
                rows.append(row)
                print("Trial", n, i + 1, row, flush=True)
            panel = dict(
                length=n,
                input_sha256=digest(prompt),
                warmup=warm,
                samples=rows,
                median=summarize(rows),
            )
            result["panels"].append(panel)
            args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
            print("Median", n, panel["median"], flush=True)
    return result


if __name__ == "__main__":
    main()
