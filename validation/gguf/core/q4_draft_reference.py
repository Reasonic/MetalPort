"""q4_draft_reference.py TAG OUT PROMPTS: the reference of t_q4_draft from recorded texts (off.py: load) and the candidates of the numpy copy (lat.py), and the texts' prompts for t_q4_write."""
import sys, numpy as np
from off import load, D
tag, out, prompts = sys.argv[1:4]; z = np.load(D/f"lat_{tag}_1.npz")
with open(out, "wb") as f, open(prompts, "w") as g:
    for name, ids, prompt, values in load(tag):
        assert (z[name+"_ids"] == ids).all() and int(z[name+"_p"]) == prompt
        n = min(len(z[name+"_top"]), len(values) - prompt + 1); top, sc = z[name+"_top"][:n], z[name+"_sc"][:n]      # a recording can lack the values of its last tokens, so leave out the passes that would see them
        e = np.exp(sc - sc.max(-1, keepdims=True)); e /= e.sum(-1, keepdims=True)
        chain, chance, pick = np.empty((n, 7), "<i4"), np.empty((n, 7), "<f4"), np.zeros(n, int); r = np.arange(n)
        for d in range(7): row = e[r, d, pick]; pick = row.argmax(-1); chain[:, d] = top[r, d, pick]; chance[:, d] = row[r, pick]
        f.write(name.encode()[:15].ljust(16, b"\0")); np.array([len(ids), prompt, len(values), n], "<i4").tofile(f)
        for x in (ids.astype("<i4"), values.astype("<f4"), top.astype("<i4"), chain, chance): f.write(x.tobytes())
        g.write(name + " " + " ".join(map(str, ids[:prompt])) + "\n"); print(name, len(ids), prompt, len(values), n, flush=True)
