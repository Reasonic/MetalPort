"""words_joules.py OUT WATTS_LOG: joules a pass from the lines "watts WAY FROM TO PASSES MS" of t_muse_draft_words and the log of the chip, one line a second. Only whole seconds inside a turn count."""
import re, sys
sec = lambda t: sum(int(x)*f for x, f in zip(t.split(":"), (3600, 60, 1)))
log = {}
for l in open(sys.argv[2]):
    m = re.match(r"(\S+)  GPU +([\d.]+)  memory +([\d.]+)  processor +([\d.]+)  Neural Engine +([\d.]+) W, GPU on +(\d+)%, clock step +([\d.]+)", l)
    if m: log[sec(m[1])] = [float(x) for x in m.groups()[1:]]
all_ = {}
for l in open(sys.argv[1]):
    if not l.startswith("watts "): continue
    _, way, a, b, passes, ms = l.split(); s = [log[t] for t in range(sec(a) + 2, sec(b)) if t in log and log[t][4] >= 90]
    if not s: print(way, a, "nothing in the log"); continue
    g, m, c, _, _, step = (sum(r[i] for r in s)/len(s) for i in range(6)); j = (g + m + c)*float(ms)/1e3; all_.setdefault(way, []).append((float(ms), g, m, c, step, j))
    print(f"{way:26} {a} {len(s)} s: {float(ms):.3f} ms, GPU {g:.1f}  memory {m:.1f}  processor {c:.1f} W, step {step:.2f}: {1e3*j:.2f} mJ a pass")
for way, r in all_.items(): print(f"{way:26} mean of {len(r)}: {sum(x[0] for x in r)/len(r):.3f} ms, {1e3*sum(x[5] for x in r)/len(r):.1f} mJ a pass, from {1e3*min(x[5] for x in r):.1f} to {1e3*max(x[5] for x in r):.1f}")
sys.exit(len(all_) < 2)
