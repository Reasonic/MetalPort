"""Calculated generation time with the cost of changing the verified width, checked against engine runs.

Changing the number of verified tokens from one step to the next rebuilds the target graph: +2.0 ms at every width
(draftTrace-16 and -32, steps with and without a change). Earlier calculations missed that.
usage: python -m validation.gguf.t_draft_policy RUN.log...
"""
import sys

from .t_draft_rules import survive, text
from .t_draft_switch import JUDGE, PROMPT, TUNE
from .t_draft_tables import load

VERIFY = {"exact": [11.0, 13.1, 14.9, 16.2, 20.2, 22.4, 24.6, 26.1], "tile": [11.0, 13.0, 14.1, 15.0, 16.1, 17.1, 18.4, 19.3]}
CHANGE, OTHER, BLOCK, MTP = float(__import__("os").environ.get("CHANGE", 2.0)), 0.35, 4.3, (0.9, 0.8)
# Generation ms measured in run 064725, exactStack kernels: native 3, DFlash2 floor .3, floor .4
ENGINE = dict(zip(("16", "32", "math1", "math2", "math3", "math4", "code1", "code2", "code3", "chat1", "chat2", "chat3", "prose1", "prose2", "prose3"),
    ((6071, 6498, 6523), (7516, 10475, 10299), (2623, 2329, 2327), (2992, 3253, 3297), (2114, 2294, 2334), (2641, 2528, 2535), (3220, 3614, 3689),
     (3303, 3461, 3542), (3469, 3974, 3928), (4097, 4709, 4609), (4186, 4744, 4875), (4049, 5098, 5074), (4444, 5243, 5201), (4457, 5295, 5227), (4961, 6088, 5871))))


def walk(tokens, chains, pick, verify, draft):
    i, last, cost, before = 0, len(tokens) - 1, 0.0, None
    while i < last:
        room = min(7, last - i - 1)
        k = min(room, pick(i, room, before))
        a = 0
        while a < k and chains[i][a] == tokens[i + 1 + a]:
            a += 1
        cost += verify[k] + (CHANGE if before is not None and k != before else 0) + draft(k) + OTHER
        before = k
        i += a + 1
    return cost


def sizes(sure, verify, allowed, fixed, rate):
    """Verify the allowed length that is worth most: expected tokens at `rate` ms each, less the time of the step."""
    def pick(i, room, before):
        alive, tokens, top, best = 1.0, 1.0, None, 0
        for k in range(room + 1):
            if k:
                alive *= sure[i][k - 1]
                tokens += alive
            if k in allowed or k == room:
                worth = tokens * rate - verify[k] - (CHANGE if before is not None and k != before else 0)
                if top is None or worth > top:
                    top, best = worth, k
        return best
    return pick


def main():
    data = load(sys.argv[1:])
    rows = {r["label"]: r for n, r in data.items() if n.startswith("t-draft-chance-exactStack-")}
    case = {}
    for l in (*TUNE, *JUDGE):
        ref, r = text(l, data), rows[l]
        case[l] = ref["tokens"], r["chains"]["window"], r["chances"]["window"], [t["chain"] + [-1] * 7 for t in ref["trace"]]
    native = lambda k: k * MTP[0] + MTP[1]
    block = lambda k: BLOCK
    print("check: calculated / engine ms for native 3, floor .3, floor .4")
    for l, (t, ours, sure, mtp) in case.items():
        got = [walk(t, mtp, lambda i, r, b: 3, VERIFY["exact"], native)]
        got += [walk(t, ours, lambda i, r, b: survive(sure[i], f, r), VERIFY["exact"], block) for f in (.3, .4)]
        print(f"  {l:7s}", "  ".join(f"{a:.0f}/{b} {100*(a/b-1):+.1f}%" for a, b in zip(got, ENGINE[l])))
    mean = lambda f, labels: sum(map(f, labels)) / len(labels)
    for kind, verify in VERIFY.items():
        extra = lambda l: PROMPT if l in ("16", "32") else 40.0
        base = {d: {l: walk(c[0], c[3], lambda i, r, b: d, verify, native) + extra(l) for l, c in case.items()} for d in (3, 5, 7)}
        d = min(base, key=lambda d: mean(lambda l: base[d][l] / base[3][l], TUNE))
        gain = lambda l, rule: 100 * (1 - walk(case[l][0], case[l][1], sizes(case[l][2], verify, *rule), verify, block) / base[d][l])
        rules = [(allowed, 0, rate) for allowed in ((3,), (1, 3), (3, 5), (0, 3), tuple(range(8))) for rate in (4, 5, 6, 7, 8, 9)]
        best = max(rules, key=lambda r: mean(lambda l: gain(l, r), TUNE))
        print(f"\n{kind}: native length {d}, DFlash2 lengths {best[0]}, {best[2]} ms per token")
        for name, labels in (("tune", TUNE), ("judge", JUDGE)):
            print(f"  {name:5s} mean {mean(lambda l: gain(l, best), labels):+.1f}% ", *(f"{l} {gain(l, best):+.1f}" for l in labels))


if __name__ == "__main__":
    main()
