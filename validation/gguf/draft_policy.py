"""Replay drafting policies offline from one drafttrace recording per prompt.

Every output position has a recorded chain, its probabilities and its cost, so
a policy's proposals and acceptance are exact for that recording. Only time is
modelled, from measured medians per width and per graph change.
"""
import argparse
import json
from pathlib import Path
from statistics import median


def costs(trace):
    width = {}
    for row in trace[1:]:  # The first block follows the prompt graph.
        width.setdefault((row["width"], row["changed"]), []).append(row["target_ms"])
    target = {k: median(v) for k, v in width.items()}
    steps = [median(r["draft_ms"][i] for r in trace if len(r["draft_ms"]) > i)
             for i in range(max(len(r["draft_ms"]) for r in trace))]
    return target, steps


def replay(tokens, trace, policy, target=None, steps=None, other=0.0):
    """policy(chances, room) returns (draft steps evaluated, tokens to verify)."""
    start = trace[0]["pos"]
    rows = {r["pos"] - start: r for r in trace}
    at, last = 0, None
    out = dict(cycles=0, draft_n=0, accepted_n=0, rejections=0, ms=0.0, widths={})
    # tokens[0] came from the prompt. A cycle at i verifies tokens[i+1:].
    while at < len(tokens) - 1:
        row = rows[at]
        room = len(tokens) - at - 2
        chance = row["chance"][:room]
        evaluated, count = policy(chance, room) if chance else (0, 0)
        guesses = row["chain"][:count]
        kept = 0
        while kept < len(guesses) and guesses[kept] == tokens[at + 1 + kept]:
            kept += 1
        width = len(guesses) + 1
        out["cycles"] += 1
        out["draft_n"] += len(guesses)
        out["accepted_n"] += kept
        out["rejections"] += kept < len(guesses)
        out["widths"][width] = out["widths"].get(width, 0) + 1
        if target:
            changed = width != last
            cost = target.get((width, changed), target.get((width, not changed)))
            out["ms"] += cost + sum(steps[:evaluated]) + other
        last = width
        at += kept + 1
    return out


def fixed(depth):
    return lambda chance, room: (min(depth, len(chance)),) * 2


def gated(floor, depth, widths=None):
    """Stop when the prefix chance falls below floor, then round down to widths."""
    def policy(chance, room):
        prefix, count = 1.0, 0
        for p in chance[:depth]:
            prefix *= p
            if prefix < floor:
                return count + 1, snap(count)
            count += 1
        return count, snap(count)

    def snap(count):
        return count if not widths else max((w - 1 for w in widths if w - 1 <= count), default=0)
    return policy


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", nargs="+", type=Path)
    parser.add_argument("--other", type=float, default=2.0, help="commit and selection ms per cycle")
    args = parser.parse_args()
    data = []
    for path in args.records:
        row = json.loads(path.read_text())
        target, steps = costs(row["trace"])
        data.append((path.stem, row["tokens"], row["trace"], target, steps))
        print(path.stem, "draft step ms", [round(x, 2) for x in steps])
        for w in range(1, 9):
            print("  width", w, *(f"{name} {target[w, c]:.2f}" for name, c in
                  (("reused", False), ("rebuilt", True)) if (w, c) in target))
    policies = {f"fixed {d}": fixed(d) for d in range(1, 8)}
    for depth in (3, 7):
        for floor in (.2, .3, .4, .5, .6, .7):
            for widths in (None, (1, 4), (1, 4, 8), (1, 2, 4), (1, 2, 4, 8)):
                policies[f"gate {floor} max {depth} widths {widths or 'any'}"] = gated(floor, depth, widths)
    table = []
    for name, policy in policies.items():
        rows = [replay(ids, trace, policy, t, s, args.other) for _, ids, trace, t, s in data]
        table.append((name, rows))
    base = dict(table)["fixed 3"]
    table.sort(key=lambda x: -min(1 - a["ms"] / b["ms"] for a, b in zip(x[1], base)))
    for name, rows in table[:15] + [t for t in table[15:] if t[0].startswith("fixed")]:
        print(f"{name:38}", *(f"{100 * (1 - a['ms'] / b['ms']):+6.1f}% cycles={a['cycles']} "
              f"accepted={a['accepted_n']}/{a['draft_n']}" for a, b in zip(rows, base)))


if __name__ == "__main__":
    main()
