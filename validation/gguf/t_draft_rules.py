"""Calculated generation time of stopping rules on recorded proposals (tile or exact step costs).

MTP pays per proposed token, so it decides after each one. DFlash2 pays once and only chooses what to verify.
stop at f: keep a token while the chance that all of the block survives is at least f.
"""
import json
import sys

from .t_draft_tables import ROOT, load

COST = {"exact": [11.0, 13.2, 14.9, 16.2, 20.2, 22.4, 24.6, 26.4], "tile": [11.0, 13.0, 14.1, 15.0, 16.1, 17.1, 18.4, 19.3]}
OTHER = 0.35    # selection and bookkeeping without score hashing
MTP_STEP, MTP_FEED, BLOCK = 0.93, 0.8, 4.2


def survive(chance, floor, limit):
    alive = 1.0
    for k in range(limit):
        alive *= chance[k]
        if alive < floor:
            return k
    return limit


def run(chains, chances, tokens, verify, floor, limit, block):
    i, last, steps, cost = 0, len(tokens) - 1, 0, 0.0
    while i < last:
        room = min(limit, last - i - 1)
        k = survive(chances[i], floor, min(room, len(chances[i])))
        a = 0
        while a < k and chains[i][a] == tokens[i + 1 + a]:
            a += 1
        made = min(room, k + 1)    # MTP must make the token that fails the test
        cost += verify[k] + OTHER + (BLOCK if block else made * MTP_STEP + MTP_FEED)
        steps += 1
        i += a + 1
    return cost, steps


def text(label, data):
    return json.loads((ROOT / f".cache/m5max/results/draftTrace-{label}.json").read_text()) if label in ("16", "32") else data["t-draft-question-" + label]


FLOORS = (0, .1, .2, .3, .4, .5, .6, .7, .8)


def main():
    data = load(sys.argv[1:])
    rows = {r["label"]: r for n, r in data.items() if n.startswith("t-draft-chance-exactStack-")}
    labels = [l for l in ("16", "32", *[n[17:] for n in data if n.startswith("t-draft-question-")])]
    for kind, verify in COST.items():
        print(f"\n{kind} kernels, generation ms at limit 7 for floors {FLOORS}. MTP3 = fixed three")
        for label in labels:
            ref = text(label, data)
            tokens = ref["tokens"]
            mtp = [t["chain"] + [-1] * 7 for t in ref["trace"]], [t["chance"] for t in ref["trace"]]
            base = run(*mtp, tokens, verify, 0, 3, False)[0]
            line = [f"{run(*mtp, tokens, verify, f, 7, False)[0]:.0f}" for f in FLOORS]
            print(f"{label:7s} MTP3 {base:.0f} | MTP", *line)
            if label in rows:
                r = rows[label]
                line = [f"{run(r['chains']['window'], r['chances']['window'], tokens, verify, f, 7, True)[0]:.0f}" for f in FLOORS]
                print(f"{'':13s}    DFl", *line)


if __name__ == "__main__":
    main()
