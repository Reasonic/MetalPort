"""Calculated: DFlash2 and native MTP take turns, and the one with less time per token goes on.

Start with DFlash2 for A steps, then MTP for A steps. Afterwards use the cheaper one by a decayed average
of ms and tokens, and give the other B steps after every C steps. MTP's rows are fed lazily, DFlash2's every step.
Tuned on some prompts, judged on others. usage: python -m validation.gguf.t_draft_duel RUN.log...
"""
import sys
from itertools import product

from .t_draft_rules import BLOCK, COST, MTP_FEED, MTP_STEP, OTHER, survive, text
from .t_draft_switch import JUDGE, PROMPT, TUNE, run
from .t_draft_tables import load

FEED = 0.37     # DFlash2's feed after an MTP step, measured


def duel(case, verify, floor, rule, native):
    first, again, gap, keep, prior = rule
    tokens, ours, sure, mtp, mtp_sure = case
    i, last, total = 0, len(tokens) - 1, 0.0
    ms, got = [0.0, 0.0], [0.0, 0.0]
    who, left, since, used = 0, first, 0, [0, 0]
    phase = 0       # 0: first DFlash2, 1: first MTP, 2: free
    while i < last:
        room = last - i - 1
        if who:
            n = min(native[0], room)
            k = survive(mtp_sure[i], native[1], min(n, len(mtp_sure[i])))
            chain, spent = mtp[i], min(n, k + 1) * MTP_STEP + MTP_FEED + FEED
        else:
            k = survive(sure[i], floor, min(7, room))
            chain, spent = ours[i], BLOCK
        a = 0
        while a < k and chain[a] == tokens[i + 1 + a]:
            a += 1
        step = verify[k] + spent + OTHER
        total += step
        i += a + 1
        used[who] += a + 1
        for w in (0, 1):
            ms[w] *= keep if w == who else 1
            got[w] *= keep if w == who else 1
        ms[who] += step
        got[who] += a + 1
        left -= 1
        if left > 0:
            continue
        if phase < 2:
            phase += 1
            if phase == 1:
                who, left = 1, first
                continue
        rate = [ms[w] / max(got[w], 1e-9) for w in (0, 1)]
        best = 0 if rate[0] < rate[1] * prior else 1
        since += 1
        if again and since % (gap // again) == 0:
            who, left = 1 - best, again
        else:
            who, left = best, again or 8
    return total, used


def main():
    data = load(sys.argv[1:])
    rows = {r["label"]: r for n, r in data.items() if n.startswith("t-draft-chance-exactStack-")}
    cases, extra = {}, {}
    for l in (*TUNE, *JUDGE):
        ref, r = text(l, data), rows[l]
        cases[l] = (ref["tokens"], r["chains"]["window"], r["chances"]["window"],
                    [t["chain"] + [-1] * 7 for t in ref["trace"]], [t["chance"] for t in ref["trace"]])
        extra[l] = PROMPT if l in ("16", "32") else 5.0
    mean = lambda f, labels: sum(map(f, labels)) / len(labels)
    for kind, verify, native, floor in (("exact", COST["exact"], (3, 0.0), .4), ("tile", COST["tile"], (5, .4), .3)):
        base = {l: run(cases[l], verify, 0, 8, 0, native=native, start="mtp")[0] + extra[l] for l in cases}
        gain = lambda rule, l: 100 * (1 - (duel(cases[l], verify, floor, rule, native)[0] + extra[l]) / base[l])
        rules = [r for r in product((8, 12, 16, 24, 32), (0, 4, 8), (32, 64, 96), (.96, .98, 1.0), (.95, 1.0, 1.05)) if r[1] or r[2] == 32]
        best = max(rules, key=lambda r: mean(lambda l: gain(r, l), TUNE))
        spread = sorted(mean(lambda l: gain(r, l), JUDGE) for r in rules)
        print(f"\n{kind}: native {native}, floor {floor}, rule first,again,gap,keep,prior {best}; judge mean over all rules {spread[0]:+.1f} .. {spread[len(spread)//2]:+.1f} .. {spread[-1]:+.1f}")
        for name, labels in (("tune", TUNE), ("judge", JUDGE)):
            for l in labels:
                alone = 100 * (1 - run(cases[l], verify, floor, 8, 0, native=native)[0] / base[l])
                print(f"  {name:5s} {l:7s} alone {alone:+6.1f}%  duel {gain(best, l):+6.1f}%  tokens DFlash2/MTP {duel(cases[l], verify, floor, best, native)[1]}")
            print(f"  {name:5s} mean  {mean(lambda l: gain(best, l), labels):+6.1f}%")


if __name__ == "__main__":
    main()
