"""Stratified selection from independent NVRTC results, without MetalPort outputs."""

import json
from collections import Counter
from pathlib import Path

from benchmarks.compatibility.fetch import digest
from benchmarks.field.corpus import CACHE, ROOT


def freeze(pool, results):
    def key(row):
        return digest("metalport-field-v1/" + row["url"] + "#" + row["body"])

    counts = Counter()
    eligible = []
    assert len(results) == len(pool) == len({r["body"] for r in pool})
    for i, res in enumerate(results):
        assert res["id"] == i
        row = pool[i]
        if res["compiled"]:
            assert res["program"] == row["program"] and res["ptx"]
            eligible.append(row)
    ranked = []
    for row in sorted(eligible, key=key):
        repo = row["repo"]
        ranked.append((counts[repo], key(row), row))
        counts[repo] += 1
    ordered = [row for _, _, row in sorted(ranked)]
    assert len(ordered) >= 200
    return ordered[:200], ordered[200:400]


def main():
    import argparse

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("results", type=Path)
    args = p.parse_args()
    selected, held = freeze(
        json.loads((CACHE / "pool.json").read_bytes()),
        json.loads(args.results.read_bytes())["rows"],
    )
    for dest, rows in (
        (ROOT / "kernels.json", selected),
        (CACHE / "reserve.json", held),
    ):
        data = json.dumps(rows, indent=2) + "\n"
        if dest.exists() and digest(dest.read_bytes()) != digest(data):
            raise ValueError("Refusing to change an existing panel")
        dest.write_text(data)
        print(
            dest,
            len(rows),
            len({x["repo"] for x in rows}),
            len({x["url"] for x in rows}),
            digest(data),
        )


if __name__ == "__main__":
    main()
