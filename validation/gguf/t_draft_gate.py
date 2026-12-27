"""Choose the verified length from the draft's own confidence. Calculated from recorded proposals and step times.

usage: python -m validation.gguf.t_draft_gate RUN.log...
best(): picks the length with the most expected tokens per ms, so no threshold is tuned on the answers.
"""
import json
import sys

from .t_draft_tables import ROOT, load

# Verification ms at widths 1..8. exact: wideTrace. tile: agent decode, run 055112, 16K.
EXACT = [11.0, 13.2, 14.9, 16.2, 20.2, 22.4, 24.6, 26.4]
TILE = [11.0, 13.0, 14.1, 15.0, 16.1, 17.1, 18.4, 19.3]
OTHER = 1.7     # selection and bookkeeping per cycle, from run 060017


def replay(chains, tokens, pick, verify, draft):
    """pick(i, room) -> proposals to verify. draft(k) -> ms. Returns steps and ms."""
    i, last, steps, cost = 0, len(tokens) - 1, 0, 0.0
    while i < last:
        room = min(7, last - i - 1)
        k = min(room, pick(i, room))
        a = 0
        while a < k and chains[i][a] == tokens[i + 1 + a]:
            a += 1
        cost += verify[k] + draft(k) + OTHER
        steps += 1
        i += a + 1
    return steps, cost


def best(chances, verify, fixed):
    """Expected tokens per ms, with the draft already paid."""
    def pick(i, room):
        alive, gain, top, choice = 1.0, 1.0, 0.0, 0
        for k in range(room + 1):
            if k:
                alive *= chances[i][k - 1]
                gain += alive
            rate = gain / (verify[k] + fixed + OTHER)
            if rate > top:
                top, choice = rate, k
        return choice
    return pick


def main():
    data = load(sys.argv[1:])
    for name, row in data.items():
        if not name.startswith("t-draft-chance-exactStack-"):
            continue
        label = row["label"]
        ref = json.loads((ROOT / f".cache/m5max/results/draftTrace-{label}.json").read_text()) if label in ("16", "32") else data["t-draft-question-" + label]
        tokens, chains, chance = ref["tokens"], row["chains"]["window"], row["chances"]["window"]
        mtp = [t["chain"] + [-1] * 7 for t in ref["trace"]]
        moved = sum(a != b for a, b in zip(chains, row["chains"]["moved"]))
        out = [f"{label:7s} moved differs at {moved}/{len(chains)}"]
        for kind, verify, draft in (("exact", EXACT, 4.6), ("tile", TILE, 4.2)):
            native = {d: replay(mtp, tokens, lambda i, r: d, verify, lambda k: k * 1.0 + 0.8)[1] for d in (3, 5, 7)}
            base = min(native.values()) if kind == "tile" else native[3]
            cells = [f"d{d} {100*(1 - replay(chains, tokens, lambda i, r: d, verify, lambda k: draft)[1]/base):+.1f}%" for d in (3, 5, 7)]
            steps, cost = replay(chains, tokens, best(chance, verify, draft), verify, lambda k: draft)
            out.append(f"  {kind}: native {({d: round(v) for d, v in native.items()})} | DFlash2 {' '.join(cells)} | gated {100*(1 - cost/base):+.1f}% steps {steps}")
        print("\n".join(out))


if __name__ == "__main__":
    main()
