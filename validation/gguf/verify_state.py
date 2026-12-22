"""Check target-only diagnostics without treating instrumented passes as timings."""

import argparse
import json
import math
import re
from pathlib import Path

from .verification_fixture import prompt_batches
from .verify_blocks import validate_control


def diagnostic(row, log, ends, count, watch, width, reject=False, split=False):
    forced = width - 1 if reject else 0
    stops = [i * (i + 1) // 2 for i in range(forced + 1)]
    if (
        row["prompt_ends"] != ends
        or row["audit_token"] != watch
        or not 2 <= watch <= count
        or row["post_first"] != count - 1
        or row["width"] != width
        or row["forced"] != forced
        or row["clean_split"] != int(split)
        or stops[-1] >= count - 1
        or row["cycles"] != forced + math.ceil((count - 1 - stops[-1]) / width)
        or not 0 <= row["first_mismatch_1based"] <= count
    ):
        raise ValueError("Wrong diagnostic protocol")
    states, decisions = {}, {}
    logits = {}
    for line in log.splitlines():
        if line.startswith("MP_LOGITS "):
            _, tokens, vocab, digest = line.split()
            if (
                logits
                or int(tokens) != count
                or int(vocab) <= 1
                or not re.fullmatch("[0-9a-f]{64}", digest)
            ):
                raise ValueError("Invalid logits digest")
            logits = dict(logits_sha256=digest, vocab=int(vocab))
        elif line.startswith("MP_STATE "):
            _, consumed, size, digest = line.split()
            n = int(consumed)
            if (
                n in states
                or int(size) <= 0
                or not re.fullmatch("[0-9a-f]{64}", digest)
            ):
                raise ValueError("Bad checkpoint")
            states[n] = dict(size=int(size), sha256=digest)
        elif line.startswith("MP_DECISION "):
            _, pos, index, best, ref, gap, matches = line.split()
            n = int(pos)
            scores = [float(x) for x in (best, ref, gap)]
            if (
                n in decisions
                or not 0 <= int(index) < width
                or matches not in ("0", "1")
                or not all(math.isfinite(x) for x in scores)
                or scores[0] < scores[1]
                or scores[2] < 0
                or (matches == "1" and scores[0] != scores[1])
            ):
                raise ValueError("Bad decision")
            decisions[n] = dict(
                index=int(index),
                top=scores[0],
                reference=scores[1],
                margin=scores[2],
                exact=matches == "1",
            )
    first = row["first_mismatch_1based"]
    expected = set(range(max(2, watch - 1), min(count, watch + 1) + 1))
    if first:
        expected.add(first)
    if (
        list(states) != [*stops, count - 1]
        or set(decisions) != expected
        or min((k for k, v in decisions.items() if not v["exact"]), default=0) != first
    ):
        raise ValueError("Missing or inconsistent diagnostic records")
    return dict(
        width=width,
        forced=forced,
        clean_split=split,
        cycles=row["cycles"],
        first_mismatch_1based=first,
        states=states,
        decisions=decisions,
        **logits,
    )


def audit(folder, prefix, watch):
    control = validate_control(folder)
    n = control["sample"]["prompt_n"]
    count = control["sample"]["predicted_n"]
    ends = prompt_batches((folder / "server.log").read_text(errors="replace"), n)
    if ends != list(map(int, (folder / "ids.txt.ends").read_text().split())):
        raise ValueError("Prompt boundaries do not match the direct server")
    trials = {}
    for key, width in (
        ("direct", 1),
        ("four", 4),
        ("eight", 8),
        ("reject", 8),
        ("split", 8),
    ):
        stem = prefix.replace("{mode}", key)
        row = json.loads(Path(stem + ".out").read_text())
        log = Path(stem + ".log").read_text(errors="replace")
        trials[key] = diagnostic(
            row,
            log,
            ends,
            count,
            watch,
            width,
            key in ("reject", "split"),
            key == "split",
        )
        if key == "direct" and trials[key]["first_mismatch_1based"]:
            raise ValueError("Direct probe differs from the server")
    compare = {
        k: v == trials["split"]["states"][k]
        for k, v in trials["reject"]["states"].items()
    }
    return dict(
        protocol="Teacher-forced target decisions. No timing. Partial-state digests include backend history.",
        prompt_n=n,
        predicted_n=count,
        prompt_ends=ends,
        model_sha256=control["model_sha256"],
        metal_sha256=control["metal_sha256"],
        server_sha256=control["server_sha256"],
        input_sha256=control["input_sha256"],
        tokens_sha256=control["sample"]["tokens_sha256"],
        output_sha256=control["sample"]["output_sha256"],
        trials=trials,
        reject_and_split_bytes_equal=compare,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument(
        "prefix", help="Local path template containing {mode} before .out and .log"
    )
    parser.add_argument("watch", type=int)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    report = audit(args.folder, args.prefix, args.watch)
    with args.out.open("x") as dest:
        json.dump(report, dest, indent=2, allow_nan=False)
        dest.write("\n")
    if any(t["first_mismatch_1based"] for t in report["trials"].values()):
        raise SystemExit("Target decisions diverged")
