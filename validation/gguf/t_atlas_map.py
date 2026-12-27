"""Performance map of an Apple GPU, no model needed. Uses only t_atlas_map.mm beside this file.

python t_atlas_map.py run OUT.json [quick|full]        all sections; quick took 109 s on an M5 Max (40 cores), full takes about 9 minutes (sum of its sections run one by one)
python t_atlas_map.py show FILE.json [FILE.json ...]   tables
python t_atlas_map.py compare A.json B.json            the same tests on two machines, B / A
python t_atlas_map.py rules FILE.json [FILE.json ...]  the few constants that predict a kernel's time, taken from the measured rows
Needs macOS 26 or later with the command line tools and 5 GB of free memory. Close other GPU programs first. Times are GPU timestamps, median of 5 (quick) or 7 (full) repeats.
"""
import json, subprocess, sys, tempfile, time
from pathlib import Path
SECTIONS = ("matrix", "layer", "experts", "memory", "overhead", "arith", "scaling", "sustain")
VALUES = ("tmacs", "gbs", "rate", "us", "ns", "median")
SKIP = {"buffers", "lane0", "lane1", "lane8", "run", "slots", "lo", "hi", "n", "ms", "reps", "groups_run", "wrong", "compile", "error", "loops", "chain_us", "chain_lo", "chain_hi", "mb", "bad", "rms", "worst",
        "bins", "first_buffers", "buffer_ms", "gaccess", "per_ms", "bin", "commit_to_start_us", "start_lo", "start_hi", "end_to_cpu_us", "end_lo", "end_hi", "commit_call_us", "gpu_us", "glu_us", "down_us", "floor_us", *VALUES}

def run(out, level):
    with tempfile.TemporaryDirectory() as tmp:
        exe = Path(tmp) / "map"
        subprocess.run(["clang++", "-std=c++17", "-fobjc-arc", "-O3", Path(__file__).with_suffix(".mm"), "-framework", "Foundation", "-framework", "Metal", "-o", exe], check=True)
        rows, began = [], time.time()
        for s in ("info", *SECTIONS):
            start = time.time()
            p = subprocess.run([exe, s, level], capture_output=True, text=True)
            new = [json.loads(line) for line in p.stdout.splitlines() if line.startswith("{")]
            rows += new
            print(f"{s:9} {len(new):4} rows {time.time() - start:6.1f} s", "" if not p.returncode else f"EXIT {p.returncode} {p.stderr[-300:]}", flush=True)
        Path(out).write_text(json.dumps(dict(level=level, seconds=time.time() - began, rows=rows)))
        print(f"{time.time() - began:.0f} s, {out}")

def load(names):
    rows = []
    for n in names: rows += json.loads(Path(n).read_text())["rows"]
    return rows
def key(r):
    # The number of threadgroups in the matrix section is chosen by the program, elsewhere it is part of the test.
    return tuple((k, v) for k, v in r.items() if k not in SKIP and not (k == "groups" and r["s"] == "matrix"))
def value(r):
    if r["s"] in ("layer", "experts") and "us" in r: return "us", r["us"]
    if "commit_to_start_us" in r: return "us", r["commit_to_start_us"] + r["end_to_cpu_us"]
    for v in VALUES:
        if r.get(v) is not None: return v, r[v]
    return None, None
def grid(title, rows, row, col, val="tmacs", form="{:.1f}"):
    """One table: distinct `row` values down, `col` values across."""
    cells = {(r.get(row), r.get(col)): r.get(val) for r in rows if r.get(val) is not None}
    if not cells: return
    order = lambda i: sorted({k[i] for k in cells}, key=lambda v: (isinstance(v, str), v))
    cols = order(1)
    print(f"\n{title}\n\n| {row} \\ {col} | " + " | ".join(map(str, cols)) + " |\n|---|" + "---:|"*len(cols))
    for a in order(0): print(f"| {a} | " + " | ".join(form.format(cells[a, c]) if (a, c) in cells else "" for c in cols) + " |")

def show(rows):
    for r in rows:
        if r["s"] in ("info", "error") or r.get("wrong") or r.get("bad"): print(r)
    m = [r for r in rows if r["s"] == "matrix" and r["tr"] == 1 and not r["fast"]]
    for f in dict.fromkeys(r["format"] for r in m):
        for s, g in dict.fromkeys((r["source"], r["scope"]) for r in m):
            part = [dict(r, NxK=f"{r['N']}x{r['K']}") for r in m if r["format"] == f and (r["source"], r["scope"]) == (s, g)]
            grid(f"TMAC/s, {f}, {s}, scope {g}: M output rows down, N columns x K inner across", part, "M", "NxK")
    l = [r for r in rows if r["s"] == "layer" and "us" in r]
    for f, K, M in dict.fromkeys((r["format"], r["K"], r["M"]) for r in l):
        part = [dict(r, kernel=f"{r['way']} T{r['T'] if r['T'] in (0, 16, 32) and r['way'] != 'simd' else '=rows'} N{r['N']} K{r['KB']} G{r['G']} {r['type']}") for r in l if (r["format"], r["K"], r["M"]) == (f, K, M)]
        for v in ("us", "chain_us"): grid(f"{f} {K} x {M}, {part[0]['mb']:.1f} MB, microseconds per layer, {'layers side by side' if v == 'us' else 'one layer after the other'}", part, "kernel", "rows", v)
    for r in rows:
        if r["s"] in ("experts", "memory", "overhead", "arith", "scaling"):
            print("; ".join(f"{k} {v:.4g}" if isinstance(v, float) else f"{k} {v}" for k, v in r.items() if k not in ("s", "n", "ms")))
        if r["s"] == "sustain": print(r["load"], r["seconds"], "s:", " ".join(f"{b:.3g}" for b in r["bins"]))

def compare(a, b):
    left = {key(r): value(r) for r in a}
    print("| test | A | B | B / A |\n|---|---:|---:|---:|")
    for r in b:
        u, y = value(r); x = left.get(key(r), (None, None))[1]
        if y is None or not x: continue
        print("| " + " ".join(str(v) for k, v in key(r)) + f" ({u}) | {x:.4g} | {y:.4g} | {y/x:.3f} |")

def rules(rows):
    """Constants of the cost model:  layer = max(bytes / unpack rate, products / peak) + tail;  experts = fixed + distinct * each."""
    pick = lambda **want: [r for r in rows if all(r.get(k) == v for k, v in want.items())]
    def top(rs, v): return max((r[v] for r in rs if r.get(v)), default=float("nan"))
    out = {}
    for f in ("half*half", "int8*int8", "int8*int4", "half*int8", "float*float"):
        for m in (8, 16, 32): out[f"matrix unit {f}, {m} rows, TMAC/s"] = top([r for r in pick(s="matrix", format=f, M=m, fast=0) if r["source"] != "device stream"], "tmacs")
    out["memory read, 1 GB, GB/s"] = top(pick(s="memory", test="read working set", bytes=1073741824.0) + pick(s="memory", test="read working set", bytes=1.07374e9), "gbs")
    out["memory read, 64 KB, GB/s"] = top(pick(s="memory", test="read working set", bytes=65536), "gbs")
    for f in ("IQ4_XS", "Q5_K", "Q6_K", "Q8_0"):
        best = {}
        for r in pick(s="layer", format=f, K=2048, M=12288):
            if r.get("us") and not r.get("bad") and r["rows"] and r["way"] in ("simd", "tile"):
                kind = "SIMD groups" if r["way"] == "simd" else "matrix unit"
                if (kind, r["rows"]) not in best or r["chain_us"] < best[kind, r["rows"]]["chain_us"]: best[kind, r["rows"]] = r
        for (kind, n), r in sorted(best.items()):
            if n in (1, 4, 8, 16, 32): out[f"{f} 2048x12288, {kind}, {n} rows, us (GB/s, tail us)"] = f"{r['chain_us']:.1f} ({r['gbs']:.0f}, {r['chain_us'] - r['us']:.1f})"
    e = [r for r in pick(s="experts", rows_each=1) if r["way"].startswith("matrix unit") and "8 SIMD" in r["way"]]
    if len(e) > 1:
        x, y = [r["distinct"] for r in e], [r["us"] for r in e]; mx, my = sum(x)/len(x), sum(y)/len(y)
        each = sum((a - mx)*(b - my) for a, b in zip(x, y))/sum((a - mx)**2 for a in x)
        out["expert layer, fixed us"], out["expert layer, us per distinct expert of 1.70 MB"] = my - each*mx, each
    for name in ("empty dispatch, concurrent, no barrier", "empty dispatch + buffer scope barrier", "encoder change (1 empty dispatch each)", "compute + blit encoder pair", "command buffer change, queued ahead"):
        for r in pick(s="overhead", test=name): out[name + ", us"] = r["us"]
    load = pick(s="scaling", load="matrix half*half 16x32x32 registers")
    if load:
        peak = max(r["rate"] for r in load); out["threadgroups for 95% of the chip"] = min(r["groups"] for r in load if r["rate"] > .95*peak)
        out["one threadgroup, half*half, TMAC/s"] = min(load, key=lambda r: r["groups"])["rate"]
    for k, v in out.items(): print(f"{k:75} {v if isinstance(v, str) else format(v, '.4g')}")

if __name__ == "__main__":
    if len(sys.argv) < 3: raise SystemExit(__doc__)
    if sys.argv[1] == "run": run(sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else "quick"); show(load([sys.argv[2]])); rules(load([sys.argv[2]]))
    elif sys.argv[1] == "show": show(load(sys.argv[2:]))
    elif sys.argv[1] == "compare": compare(load([sys.argv[2]]), load([sys.argv[3]]))
    elif sys.argv[1] == "rules": rules(load(sys.argv[2:]))
    else: raise SystemExit(__doc__)
