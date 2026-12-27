"""Tokens per second against check time, from recorded proposals. Calculated, not timed.
usage: python -m validation.gguf.t_rows_breakeven COSTS.json RUN.log...
COSTS.json: {"checks": {"name": {"2": ms, "4": ms, ...}}, "mtp": {"fixed": ms, "step": ms}, "dflash2": {"name": {"fixed": ms, "3": ms, "7": ms}}}
All times are per cycle. "fixed" is everything besides the check and the draft."""
import json
import sys

from .t_draft_report import summary
from .t_draft_tables import cases, load


def curves(paths):
    out = {}
    for label, (tokens, mtp, row) in cases(load(paths)).items():
        n = len(tokens) - 8
        for name, chains in (("mtp", mtp), ("dflash2", row["chains"]["window"])):
            alive = [sum(all(chains[i][k] == tokens[i + 1 + k] for k in range(d + 1)) for i in range(n)) / n for d in range(7)]
            out[label, name] = dict(survive=[round(a, 3) for a in alive],
                                    step={d: summary(chains, tokens, d)["tokens_per_step"] for d in range(1, 8)})
    return out


def between(table, rows):
    """Straight line between measured numbers of rows."""
    points = sorted((int(k), v) for k, v in table.items())
    for (a, x), (b, y) in zip(points, points[1:]):
        if a <= rows <= b:
            return x + (y - x) * (rows - a) / (b - a)
    raise ValueError(rows)


def main():
    costs, table = json.loads(open(sys.argv[1]).read()), curves(sys.argv[2:])
    labels = sorted({k for k, _ in table}, key=lambda x: (not x.isdigit(), x))
    for name, checks in costs["checks"].items():
        print("\nCHECK", name, checks)
        for label in labels:
            m, f = table[label, "mtp"]["step"], table[label, "dflash2"]["step"]
            fixed, step = costs["mtp"]["fixed"], costs["mtp"]["step"]
            mtp = {d: 1000 * m[d] / (between(checks, d + 1) + fixed + step * d) for d in range(1, 8)}
            line = " ".join(f"m{d} {v:4.0f}" for d, v in mtp.items() if d in (2, 3, 4, 5, 7))
            for arm, c in costs["dflash2"].items():
                rate = {d: 1000 * f[d] / (between(checks, d + 1) + c["fixed"] + c[str(d)]) for d in (3, 7)}
                # Longest check of 8 rows at which seven DFlash2 tokens equal three MTP tokens.
                even = 1000 * f[7] / mtp[3] - c["fixed"] - c["7"]
                line += f" | {arm} d3 {rate[3]:4.0f} d7 {rate[7]:4.0f} even8 {even:5.1f}"
            print(f"{label:7s} {line}")


if __name__ == "__main__":
    main()
