# compare_guesses.py NEW OLD [TEXT,TEXT,...]: tokens a round at the same places of the same answers, as the yardstick of 1 January says: blocks of 32 places, two standard errors
import sys, statistics as st
def rounds(kept):       # mean number of rounds for the whole text, over 16 first places
    n = 0
    for first in range(16):
        i = first
        while i < len(kept): i += kept[i]; n += len(kept)/(len(kept) - first)
    return n/16
def read(path):
    out, name, tokens = {}, None, None
    for l in open(path):
        w = l.split()
        if w[0] == "text": name = w[1]
        elif w[0] == "tokens": tokens = w[1:]
        else: out[name, w[1]] = (tokens, [int(x) for x in w[2:]])
    return out
a, b = read(sys.argv[1]), read(sys.argv[2])
for rows in sorted({k[1] for k in a} & {k[1] for k in b}, key=int):
    blocks, all_a, all_b, ra, rb = [], [], [], 0, 0
    for (name, r), (t, x) in a.items():
        if r != rows or len(sys.argv) > 3 and name not in sys.argv[3].split(","): continue
        u, y = b[name, r]
        assert t == u, name
        na, nb = rounds(x), rounds(y)
        ra += na; rb += nb
        print(f"{rows:>3} rows {name:<9} {st.mean(x):.3f} against {st.mean(y):.3f} ({(st.mean(x)/st.mean(y)-1)*100:+.1f}%), other at {sum(p != q for p, q in zip(x, y))} of {len(x)} places, rounds {na:.1f} against {nb:.1f}")
        blocks += [st.mean(p - q for p, q in zip(x[i:i+32], y[i:i+32])) for i in range(0, len(x), 32) if len(x[i:i+32]) >= 16]
        all_a += x; all_b += y
    d, e, m = st.mean(all_a) - st.mean(all_b), st.stdev(blocks)/len(blocks)**.5, st.mean(all_b)
    print(f"{rows:>3} rows all: {st.mean(all_a):.4f} against {m:.4f}, {d/m*100:+.2f}% +- {2*e/m*100:.2f}% (two standard errors, {len(blocks)} blocks); rounds {ra:.1f} against {rb:.1f}, so {(rb/ra - 1)*100:+.2f}% tokens a round. {'good' if (d - 2*e)/m >= -.005 else 'not shown to be good'}")
