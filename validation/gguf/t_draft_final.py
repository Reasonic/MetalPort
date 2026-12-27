"""Calculated: DFlash2 verifies 3 or 7 tokens, alone or taking turns with native MTP. Width change costs 3.9 ms (fitted to run 064725).

Tuned on seven prompts, judged on eight others. usage: python -m validation.gguf.t_draft_final RUN.log...
"""
import sys
from itertools import product

from .t_draft_policy import BLOCK, MTP, OTHER, VERIFY, sizes, walk
from .t_draft_rules import text
from .t_draft_switch import JUDGE, PROMPT, TUNE
from .t_draft_tables import load

CHANGE, FEED = 3.9, 0.37


def play(case, verify, rate, rule, native=3):
    """rule None: DFlash2 alone. Otherwise first,again,gap,keep,prior as in the Duel plugin."""
    tokens, ours, sure, mtp = case
    first, again, gap, keep, prior = rule or (10 ** 9, 0, 1, 1.0, 1.0)
    i, last, total, before = 0, len(tokens) - 1, 0.0, None
    ms, got, used = [0.0, 0.0], [0.0, 0.0], [0, 0]
    who, left, since, phase = 0, first, 0, 0
    while i < last:
        room = min(7, last - i - 1)
        if who:
            k, chain = min(native, room), mtp[i]
            step = k * MTP[0] + MTP[1] + FEED
        else:
            alive, gain = 1.0, 0.0
            for j in range(room):
                alive *= sure[i][j]
                gain += alive if j >= 3 else 0
            worth = gain * rate - (verify[7] - verify[3]) - (CHANGE if before != 7 else 0) + (CHANGE if before != 3 else 0)
            k, chain, step = min(room, 7 if worth > 0 else 3), ours[i], BLOCK
        a = 0
        while a < k and chain[a] == tokens[i + 1 + a]:
            a += 1
        step += verify[k] + OTHER + (CHANGE if before is not None and before != k else 0)
        before = k
        total += step
        i += a + 1
        used[who] += a + 1
        ms[who] = ms[who] * keep + step
        got[who] = got[who] * keep + a + 1
        left -= 1
        if left > 0:
            continue
        if phase < 2:
            phase += 1
            if phase == 1:
                who, left = 1, first
                continue
        best = 0 if ms[0] / got[0] < prior * ms[1] / got[1] else 1
        since += 1
        if again and since % max(1, gap // again) == 0:
            who, left = 1 - best, again
        else:
            who, left = best, again or 8
    return total, used


def main():
    data = load(sys.argv[1:])
    rows = {r["label"]: r for n, r in data.items() if n.startswith("t-draft-chance-exactStack-")}
    case = {}
    for l in (*TUNE, *JUDGE):
        ref, r = text(l, data), rows[l]
        case[l] = ref["tokens"], r["chains"]["window"], r["chances"]["window"], [t["chain"] + [-1] * 7 for t in ref["trace"]]
    extra = lambda l: PROMPT if l in ("16", "32") else 40.0
    mean = lambda f, labels: sum(map(f, labels)) / len(labels)
    for kind, verify in VERIFY.items():
        base = {l: walk(c[0], c[3], lambda i, r, b: 3, verify, lambda k: k * MTP[0] + MTP[1]) + extra(l) for l, c in case.items()}
        alone = lambda l, rate: 100 * (1 - play(case[l], verify, rate, None)[0] / base[l])
        turns = lambda l, rate, rule: 100 * (1 - (play(case[l], verify, rate, rule)[0] + extra(l)) / base[l])
        rate = max((3, 4, 5, 6, 7, 8), key=lambda r: mean(lambda l: alone(l, r), TUNE))
        rules = [r for r in product((8, 12, 16, 24, 32), (0, 4, 8), (32, 64, 96), (.96, .98, 1.0), (.95, 1.0, 1.05)) if r[1] or r[2] == 32]
        rule = max(rules, key=lambda r: mean(lambda l: turns(l, rate, r), TUNE))
        print(f"\n{kind}: rate {rate}, turns {rule}, against native 3")
        for name, labels in (("tune", TUNE), ("judge", JUDGE)):
            print(f"  {name:5s} alone {mean(lambda l: alone(l, rate), labels):+.1f}% ", *(f"{l} {alone(l, rate):+.1f}" for l in labels))
            print(f"  {name:5s} turns {mean(lambda l: turns(l, rate, rule), labels):+.1f}% ", *(f"{l} {turns(l, rate, rule):+.1f}" for l in labels))


if __name__ == "__main__":
    main()
