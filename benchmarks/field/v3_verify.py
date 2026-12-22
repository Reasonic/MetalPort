"""Check rank reports against the pinned V3 or R1 layout and compare a repeat run."""

import argparse
import json
import math
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .v3_ranges import Checkpoint, add_model, digest, verify


def pair(directory):
    return [json.loads((directory / f"rank{i}.json").read_text()) for i in range(2)]


def describe(ckpt, ranks):
    verify(len(ranks) == 2, "Need both ranks")
    primary = ranks[0]
    tokens = primary["tokens"]
    prompt = primary["prompt"]
    verify(
        1 <= len(tokens) <= 16
        and 1 <= len(prompt) <= 16
        and all(type(i) is int and 0 <= i < 129280 for i in prompt + tokens),
        "Invalid prompt or generation",
    )
    steps = len(tokens)
    expected = [list(range(3, 61)) * steps, list(range(61)) * steps]
    ranges = set()
    active = []
    for rank, info in enumerate(ranks):
        verify(
            (info["rank"], info["world"], info["revision"]) == (rank, 2, ckpt.revision),
            "Wrong rank or revision",
        )
        verify(info["layers"] == expected[1], "Missing layer execution")
        verify(info["local_fields"] == 23123, "Unexpected rank parameter count")
        verify([v[0] for v in info["routes"]] == expected[0], "Missing gate execution")
        verify(
            all(
                info[k] == primary[k]
                for k in ("torch", "tokens", "prompt", "top", "cache")
            ),
            "Rank outputs differ",
        )
        verify(len(info["cache"]) == len(info["top"]) == steps, "Incomplete generation")
        verify(
            all(
                len(set(row)) == len(row) == 61
                and all(re.fullmatch("[a-f0-9]{64}", h) for h in row)
                for row in info["cache"]
            ),
            "Incomplete attention caches",
        )
        for ids, scores, sha in info["top"]:
            verify(
                len(ids) == len(scores) == 1
                and len(set(ids[0])) == len(ids[0]) == len(scores[0]) == 5
                and all(type(i) is int and 0 <= i < 129280 for i in ids[0])
                and all(math.isfinite(v) for v in scores[0])
                and scores[0] == sorted(scores[0], reverse=True)
                and re.fullmatch("[a-f0-9]{64}", sha),
                "Incomplete logit summary",
            )
        verify(
            [r[0][0][0] for r in info["top"]] == tokens, "Generated token is not top 1"
        )
        counts = info["counts"]
        verify(
            counts.get("gloo/staged_sum") == 181 * steps
            and counts.get("gloo/staged_gather") == steps,
            "Collectives mismatch",
        )
        groups = {(i, None) for i in range(-1, 62)}
        local_calls = 0
        for n, (layer, ids, owned) in enumerate(info["routes"]):
            rows = primary["routes"][n][1]
            verify(
                rows == ids and len(rows) == (len(prompt) if n < 58 else 1),
                "Wrong routed positions",
            )
            verify(
                all(
                    len(row) == len(set(row)) == 8 and min(row) >= 0 and max(row) < 256
                    for row in rows
                ),
                "Invalid route",
            )
            wanted = {e for row in rows for e in row}
            verify(
                owned == sorted(e for e in wanted if e // 128 == rank),
                "Missing or duplicated expert",
            )
            local_calls += len(owned)
            groups.update((layer, e) for e in owned)
        # Five attention matrices and three dense/shared matrices per layer.
        matrices = steps * 61 * 8 + 3 * local_calls
        verify(
            counts["fp8.scaled_weight/block"]
            == counts["e4m3.unpack/metal"]
            == matrices,
            "Unexpected FP8 matrix count",
        )
        needed = {f"{k}-{a}-{b}" for group in groups for k, a, b in ckpt.spans(group)}
        verify(
            sorted(needed) == info["ranges"],
            "Active checkpoint reads differ from routes",
        )
        ranges.update(needed)
        active.append(local_calls)
    summary = dict(
        revision=ckpt.revision,
        torch=primary["torch"],
        prompt=prompt,
        tokens=tokens,
        cache_layers=61,
        ranks=2,
        local_expert_calls=active,
        sizes=sum(int(s.split("-")[2]) - int(s.split("-")[1]) for s in ranges),
        range_count=len(ranges),
        seconds=max(i["seconds"] for i in ranks),
    )
    if any("step_seconds" in i for i in ranks):
        for info in ranks:
            values = info["step_seconds"]
            verify(
                len(values) == steps
                and all(math.isfinite(v) and v > 0 for v in values)
                and sum(values) <= info["seconds"],
                "Invalid per-step timing",
            )
        summary["step_seconds"] = [
            max(i["step_seconds"][step] for i in ranks) for step in range(steps)
        ]
    return summary, sorted(ranges)


def compare_repeat(ckpt, original, fresh):
    summary, ranges = describe(ckpt, original)
    other, names = describe(ckpt, fresh)
    verify(summary["torch"] == other["torch"], "Repeat changed PyTorch build")
    verify(names == ranges, "Repeat touched different weights")
    for old, new in zip(original, fresh, strict=True):
        for k in ("routes", "tokens", "cache", "top", "local_fields", "prompt"):
            verify(old[k] == new[k], f"Repeat mismatch in {k}")
        verify(new["prefix_preserved"], "Missing prefix check")
    return other


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("cache", type=Path)
    p.add_argument("run", type=Path)
    add_model(p)
    p.add_argument("--write-lock", type=Path)
    p.add_argument("--repeat", type=Path)
    args = p.parse_args()
    ckpt = Checkpoint(args.cache, model=args.model)
    original = pair(args.run)
    summary, ranges = describe(ckpt, original)
    if args.write_lock:
        with ThreadPoolExecutor(3) as pool:
            hashes = dict(
                zip(
                    ranges,
                    pool.map(digest, (ckpt.root / name for name in ranges)),
                    strict=True,
                )
            )
        with args.write_lock.open("x") as f:
            json.dump(hashes, f, indent=1)
            f.write("\n")
    if args.repeat:
        other = compare_repeat(ckpt, original, pair(args.repeat))
        summary["repeat_seconds"] = other["seconds"]
        if "step_seconds" in other:
            summary["repeat_step_seconds"] = other["step_seconds"]
        summary["repeat_exact"] = True
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
