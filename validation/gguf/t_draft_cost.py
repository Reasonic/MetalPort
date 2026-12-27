"""Combine recorded acceptance with measured step costs. usage: ... RUN.log...
Calculated, not timed: request-level claims need a real engine run.

Every width uses its median verification time from wideTrace. The native arm uses
the same model with MTP chains, so both sides carry the same simplification.
"""
import json
import statistics
import sys

from .t_draft_report import summary, walk
from .t_draft_tables import ROOT, cases, load


def widths(n):
    trace = json.loads((ROOT / f".cache/m5max/results/wideTrace-{n}.json").read_text())["trace"]
    pick = lambda w: statistics.median(r["target_ms"] for r in trace if r["width"] == w and not r["changed"])
    step = [statistics.median(r["draft_ms"][i] for r in trace if len(r["draft_ms"]) > i) for i in range(7)]
    return {w: pick(w) for w in range(1, 9)}, step


def total(kept, verify, draft, feed):
    return sum(verify[k + 1] + (draft(k) if k else 0) + feed for _, k in kept)


def main():
    data = cases(load(sys.argv[1:]))
    for label in ("16", "32"):
        if label not in data:
            continue
        tokens, mtp, row = data[label]
        verify, step = widths(label)
        engine = json.loads((ROOT / f".cache/m5max/results/engine{label}.json").read_text())["stats"]
        cycles = sum(engine["widths"].values())
        replay = engine["replay_ms"] / cycles
        base = total(walk(mtp, tokens, 3), verify, lambda k: sum(step[:k]), replay)
        print(f"\n{label}K verification ms", {w: round(v, 1) for w, v in verify.items()}, "MTP replay", round(replay, 2))
        for d in range(3, 8):
            native = total(walk(mtp, tokens, d), verify, lambda k: sum(step[:k]), replay)
            t = row["timing"][str(d)]
            kept = walk(row["chains"]["window"], tokens, d)
            new = total(kept, verify, lambda k: t["draft_ms"], t["feed_ms"])
            steps = len(kept)
            even = (base - steps * (t["draft_ms"] + t["feed_ms"])) / steps
            s = summary(row["chains"]["window"], tokens, d)
            print(f"  depth {d}: MTP {native:.0f} ms ({100*(1-native/base):+.1f}%)  DFlash2 {s['tokens_per_step']:.2f} tok/step, {new:.0f} ms ({100*(1-new/base):+.1f}%)"
                  f"  break-even verification {even:.1f} ms, for +5% {(0.95*base - steps*(t['draft_ms']+t['feed_ms']))/steps:.1f} ms, now {verify[d+1]:.1f}")


if __name__ == "__main__":
    main()
