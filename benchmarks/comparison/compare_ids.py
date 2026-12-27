"""Summarize local fixed-ID runs without including prompt or response text."""

from collections import defaultdict
import argparse
import hashlib
import json
from pathlib import Path
from statistics import median
from tokenizers import Tokenizer


def canonical(value):
    return json.dumps(
        value,
        separators=(",", ":"),
        sort_keys=True,
        ensure_ascii=False,
        allow_nan=False,
    )


def digest(ids):
    return hashlib.sha256(canonical(ids).encode()).hexdigest()


def summarize(root, tokenizer):
    cases = json.loads((root / "trial.json").read_text())
    tok = Tokenizer.from_file(str(tokenizer))
    record = {}
    samples = defaultdict(dict)
    warm_cases = root / "warm.json"
    warm = json.loads(warm_cases.read_text()) if warm_cases.exists() else {}
    for file in sorted(root.glob("*-*-*.json")):
        mode, index, name = file.stem.split("-", 2)
        repeated = mode in {"warmir8", "warmir12", "warmir16", "warmdirect", "warmmlx"}
        if (
            not repeated and mode not in {"direct", "mtp", "inferrax", "mlx"}
        ) or not index.isdigit():
            continue
        r = json.loads(file.read_text())
        item = warm[name] if repeated else cases[name]
        if repeated and "official-" in name:
            if name[-1] == "0":
                continue
            if name[-1] not in "12345" or index != "0":
                raise ValueError("Unexpected repeat")
            index = name[-1]
            name = name[:-1]
        if item["ids"] != cases[name]["ids"] or item["limit"] != cases[name]["limit"]:
            raise ValueError("Work changed")
        if mode.startswith("warmir") and r["cache_mib"] != int(mode[6:]) * 1024:
            raise ValueError("Cache mismatch")
        ids = item["ids"]
        if (
            r["name"] != file.stem.split("-", 2)[2]
            or digest(ids) != r["input_sha256"]
            or item["sha256"] != digest(ids)
            or tok.decode(ids, False) != item["text"]
            or r["cached"] != 0
        ):
            raise ValueError(f"Invalid pairing for {file}")
        tokens = r["tokens"]
        ttft, wall = r["ttft"], r["seconds"]
        if not (0 < len(tokens) <= item["limit"] and 0 < ttft < wall):
            raise ValueError(f"Invalid timing for {file}")
        row = dict(
            index=int(index),
            output_tokens=len(tokens),
            output_hash=digest(tokens),
            ttft_s=ttft,
            seconds=wall,
            input_per_ttft=len(ids) / ttft,
            generation_tps=(len(tokens) - 1) / (wall - ttft)
            if len(tokens) > 1
            else None,
            rss_kib_highwater_sample=r.get("rss_kib"),
            desktop_samples_so_far=r.get("busy_samples"),
        )
        if "finish" in r:
            row["finish"] = r["finish"]
        for field in (
            "expert_reads",
            "expert_resident",
            "shared",
            "mlx_peak",
            "mlx_expert_mib",
        ):
            if field in r:
                row[field] = r[field]
        clean = list(tokens)
        if clean and clean[-1] in (248046, 248044):
            clean.pop()
        if item["expected"] is not None:
            try:
                response = json.loads(tok.decode(clean, False).strip())
                row["correct"] = canonical(response) == canonical(item["expected"])
                row["valid_json"] = True
            except ValueError:
                row["correct"] = False
                row["valid_json"] = False
        if mode in samples[(index, name)]:
            raise ValueError(f"Duplicate sample for {file}")
        samples[(index, name)][mode] = clean
        c = record.setdefault(
            name,
            dict(
                prompt_tokens=len(ids),
                input_hash=digest(ids),
                limit=item["limit"],
                trials={},
                comparisons=[],
            ),
        )
        c["trials"].setdefault(mode, []).append(row)
    for name, c in record.items():
        for mode, rows in c["trials"].items():
            if len(rows) < 2:
                continue
            ref = next((r for r in rows if r["index"] == 1), rows[0])
            left = samples[(str(ref["index"]), name)][mode]
            for row in rows:
                right = samples[(str(row["index"]), name)][mode]
                row["reference_index"] = ref["index"]
                row["prefix_equal_to_reference"] = next(
                    (i for i, (x, y) in enumerate(zip(left, right)) if x != y),
                    min(len(left), len(right)),
                )
    for (index, name), engines in sorted(samples.items()):
        c = record[name]
        for a, b in (
            ("inferrax", "mlx"),
            ("direct", "mtp"),
            ("direct", "inferrax"),
            ("inferrax", "warmir12"),
            ("inferrax", "warmir16"),
            ("inferrax", "warmmlx"),
            ("warmir8", "warmir16"),
            ("warmir8", "warmir12"),
            ("warmir12", "warmir16"),
            ("warmir16", "warmmlx"),
            ("warmir8", "warmmlx"),
            ("warmdirect", "warmir16"),
        ):
            if a not in engines or b not in engines:
                continue
            left, right = engines[a], engines[b]
            first = next(
                (i for i, (x, y) in enumerate(zip(left, right)) if x != y),
                min(len(left), len(right)),
            )
            c["comparisons"].append(
                dict(
                    index=int(index),
                    engines=[a, b],
                    prefix_equal=first,
                    exact=left == right,
                )
            )
    for mode in ("mlx", "warmmlx"):
        sizes = {
            r.get("mlx_expert_mib", 0)
            for c in record.values()
            for r in c["trials"].get(mode, [])
        }
        if len(sizes) > 1:
            raise ValueError(f"Mixed MLX cache sizes in {mode}")
    return record


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("tokenizer", type=Path)
    p.add_argument("output", type=Path)
    args = p.parse_args()
    results = summarize(args.root, args.tokenizer)
    if not results:
        p.error("No complete samples")
    for mode in (
        "direct",
        "mtp",
        "inferrax",
        "mlx",
        "warmir8",
        "warmir12",
        "warmir16",
        "warmdirect",
        "warmmlx",
    ):
        scores = []
        for key, case in results.items():
            runs = case["trials"].get(mode, [])
            if not runs:
                continue
            if "correct" in runs[0]:
                scores.append(runs[0]["correct"])
                continue
            valid = [r for r in runs if r["output_tokens"] == case["limit"]]
            stats = (
                [
                    round(median(r[k] for r in valid), 3)
                    for k in ("ttft_s", "input_per_ttft", "generation_tps", "seconds")
                ]
                if valid
                else []
            )
            print(mode, key, len(valid), stats)
        if scores:
            print(mode, "quality", sum(scores), len(scores))
    args.output.write_text(json.dumps(results, indent=2, allow_nan=False) + "\n")
