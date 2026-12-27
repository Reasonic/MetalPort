"""Calculated: start with DFlash2, move once to native MTP when it accepts too little.

Rule: after every 8 steps, if the last W steps gave fewer than T tokens each, use MTP for the rest.
MTP's hidden rows are kept and fed in one go at the switch. Its prompt history has to be prepared either way.
Tuned on some prompts, judged on others. usage: python -m validation.gguf.t_draft_switch RUN.log...
"""
import sys
from collections import deque
from itertools import product

from .t_draft_rules import BLOCK, COST, MTP_FEED, MTP_STEP, OTHER, survive, text
from .t_draft_tables import load

TUNE = ("16", "chat1", "chat2", "code1", "math1", "math2", "prose1")
JUDGE = ("32", "chat3", "code2", "code3", "math3", "math4", "prose2", "prose3")
PROMPT = 120.0      # extra prompt ms for MTP, measured at 16K, run 060017. Scaled by prompt length below.
CATCH_UP = 15.0     # estimate, one MTP pass over the kept rows


def run(case, verify, floor, window, limit, depth=7, native=(3, 0.0), start="draft"):
    tokens, ours, sure, mtp, mtp_sure = case
    i, last, cost, steps, moved = 0, len(tokens) - 1, 0.0, 0, start == "mtp"
    recent = deque(maxlen=window)
    where = -1
    while i < last:
        room = last - i - 1
        if moved:
            limit_n, f = min(native[0], room), native[1]
            k = survive(mtp_sure[i], f, min(limit_n, len(mtp_sure[i])))
            chain, spent = mtp[i], min(limit_n, k + 1) * MTP_STEP + MTP_FEED
        else:
            limit_n = min(depth, room)
            k = survive(sure[i], floor, limit_n)
            chain, spent = ours[i], BLOCK
        a = 0
        while a < k and chain[a] == tokens[i + 1 + a]:
            a += 1
        cost += verify[k] + spent + OTHER
        i += a + 1
        steps += 1
        if not moved:
            recent.append(a + 1)
            if limit and steps % 8 == 0 and len(recent) == window and sum(recent) / window < limit:
                moved, where = True, i
                cost += CATCH_UP
    return cost, where


def main():
    data = load(sys.argv[1:])
    rows = {r["label"]: r for n, r in data.items() if n.startswith("t-draft-chance-exactStack-")}
    cases, extra = {}, {}
    for l in (*TUNE, *JUDGE):
        ref, r = text(l, data), rows[l]
        cases[l] = (ref["tokens"], r["chains"]["window"], r["chances"]["window"],
                    [t["chain"] + [-1] * 7 for t in ref["trace"]], [t["chance"] for t in ref["trace"]])
        extra[l] = PROMPT if l in ("16", "32") else 5.0
    for kind, verify in COST.items():
        # The native baseline is tuned on the same prompts, so both sides get the same chance.
        natives = [(3, 0.0)] + [(d, f) for d in (5, 7) for f in (0, .3, .4, .5, .6)]
        score = lambda pick, labels: sum(pick(l) for l in labels) / len(labels)
        base = {n: {l: run(cases[l], verify, 0, 8, 0, native=n, start="mtp")[0] + extra[l] for l in cases} for n in natives}
        native = min(natives, key=lambda n: score(lambda l: base[n][l] / base[3, 0.0][l], TUNE))
        gain = lambda rule, l, fixed: 100 * (1 - (run(cases[l], verify, *rule, native=native)[0] + (0 if fixed else extra[l])) / base[native][l])
        alone = max((( f, 8, 0) for f in (.2, .3, .4, .5)), key=lambda r: score(lambda l: gain(r, l, True), TUNE))
        rules = list(product((.2, .3, .4, .5), (16, 24, 32, 48), (2.0, 2.2, 2.4, 2.6, 2.8, 3.0)))
        best = max(rules, key=lambda r: score(lambda l: gain(r, l, False), TUNE))
        print(f"\n{kind}: native baseline tuned to depth,floor {native}; DFlash2 alone floor {alone[0]}; switch floor,window,limit {best}")
        for name, labels in (("tune", TUNE), ("judge", JUDGE)):
            for l in labels:
                print(f"  {name:5s} {l:7s} DFlash2 alone {gain(alone, l, True):+6.1f}%  switch {gain(best, l, False):+6.1f}%  moved at token {run(cases[l], verify, *best, native=native)[1]}")
            print(f"  {name:5s} mean    DFlash2 alone {score(lambda l: gain(alone, l, True), labels):+6.1f}%  switch {score(lambda l: gain(best, l, False), labels):+6.1f}%")


if __name__ == "__main__":
    main()
