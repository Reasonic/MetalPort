"""Where does the 2,048-token window hurt? Compare first proposals of both drafts on the same positions.
A token is 'far' when the pair (previous token, token) occurs earlier in the request, but not in the last 2,048 tokens."""
import sys
from collections import Counter
from .t_draft_tables import ROOT, cases, load


def main():
    for label, (tokens, mtp, row) in cases(load(sys.argv[1:])).items():
        if label not in ("16", "32"):
            continue
        n, count, *ids = map(int, (ROOT / f".cache/verify1222/post/direct{label}/ids.txt").read_text().split())
        assert ids[n:] == tokens
        last = {}
        for i in range(1, n):
            last[ids[i - 1], ids[i]] = i
        table = Counter()
        ours = row["chains"]["window"]
        for j in range(count - 1):
            p = n + j
            pair = ids[p], ids[p + 1]
            seen = last.get(pair)
            kind = "new" if seen is None else "near" if p - seen < 2048 else "far"
            table[kind, mtp[j][0] == ids[p + 1], ours[j][0] == ids[p + 1]] += 1
            last[pair] = p + 1
        print(label)
        for kind in ("near", "far", "new"):
            c = {k[1:]: v for k, v in table.items() if k[0] == kind}
            total = sum(c.values())
            print(f"  {kind:4s} {total:4d} positions, first token right: MTP {100*(c.get((True, True), 0)+c.get((True, False), 0))/total:.0f}%  DFlash2 {100*(c.get((True, True), 0)+c.get((False, True), 0))/total:.0f}%")


if __name__ == "__main__":
    main()
