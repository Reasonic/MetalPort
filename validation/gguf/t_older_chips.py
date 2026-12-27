"""Exact and fast mode against official llama.cpp on a Mac without a matrix unit, one model per call.

python t_older_chips.py BACKEND MODEL OUT.json [--wait] [--off]     BACKEND comes from build_modes, with its stock folder.
Same token IDs in, greedy, 64 tokens out, prompts of 40, 700 and 3,000 tokens. The three engines run in turn, three rounds.
exact must give the tokens of llama.cpp. fast may differ. --off switches the matrix unit off on an M5.
--wait runs each engine only after the GPU was quiet for 15 s and nobody used keyboard or mouse for a minute.
"""
import json, os, re, socket, statistics, subprocess, sys, time, urllib.request
from pathlib import Path
from metalport.gguf.engine import Engine

backend, model, out = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
if "--off" in sys.argv: os.environ["GGML_METAL_TENSOR_DISABLE"] = "1"
WORDS = "The harbour master wrote down every ship, its cargo, the weather and the name of the captain before noon. ".split()

def number(cls, key):
    s = subprocess.check_output(["ioreg", "-r", "-d1", "-c", cls], text=True, errors="replace"); m = re.search(re.escape(key) + r'"\s*=\s*(\d+)', s)
    return int(m[1]) if m else 0
def quiet(limit=6*3600):
    if "--wait" not in sys.argv: return
    good, end = 0, time.time() + limit
    while good < 5:
        if time.time() > end: raise SystemExit("this Mac was never quiet")
        idle = number("IOHIDSystem", "HIDIdleTime")/1e9 > 60
        good = good + 1 if idle and number("IOAccelerator", "Device Utilization %") < 10 else 0; time.sleep(3)

def post(port, path, body, timeout=300):
    r = urllib.request.Request(f"http://127.0.0.1:{port}{path}", json.dumps(body).encode(), {"Content-Type": "application/json"})
    return json.load(urllib.request.urlopen(r, timeout=timeout))
def stock(prompts, count=64):
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    p = subprocess.Popen([backend/"stock/llama-server", "-m", model, "-c", "4096", "-b", "4096", "-ub", "2048", "-ngl", "99", "-fa", "on", "-np", "1", "--port", str(port), "--no-webui"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    try:
        for _ in range(240):
            if p.poll() is not None: raise SystemExit("llama-server stopped")
            try: urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2); break
            except OSError: time.sleep(0.25)
        ids = prompts or [post(port, "/tokenize", dict(content=" ".join((WORDS*200)[k:k + n]) + "\nQuestion: what did the harbour master write down? Answer:", add_special=True))["tokens"] for k, n in ((0, 25), (3, 560), (5, 2450))]
        res = []
        for x in [ids[1]] + ids:       # the first one only warms up
            d = post(port, "/completion", dict(prompt=x, n_predict=count, temperature=0, top_k=1, cache_prompt=False, return_tokens=True, ignore_eos=True)); t = d["timings"]
            res.append(dict(tokens=d["tokens"], prompt_ms=t["prompt_ms"], generate_ms=t["predicted_ms"]))
        return ids, res[1:]
    finally: p.terminate(); p.wait(20)
def ours(mode, ids, count=64):
    extra = {} if mode == "exact" else dict(allow_untested=True)
    with Engine(model, backend=backend, context=4096, mode=mode, **extra) as e:
        res = [e.generate_ids(x, max_tokens=count, stop_eos=False) for x in [ids[1]] + ids][1:]
        return [dict(tokens=r["tokens"], prompt_ms=r["stats"]["prompt_ms"], generate_ms=r["stats"]["decode_ms"]) for r in res]

ids, rounds = None, []
for i in range(3):
    row = {}
    for arm in (["stock", "exact", "fast"] if i % 2 == 0 else ["fast", "exact", "stock"]):
        quiet()
        if arm == "stock": ids, row[arm] = stock(ids)
        else: row[arm] = ours(arm, ids)
    rounds.append(row)
chip = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
med = lambda arm, j, k: statistics.median(r[arm][j][k] for r in rounds)
rows = [dict(prompt=len(ids[j]), **{arm: dict(prompt_tps=round(1000*len(ids[j])/med(arm, j, "prompt_ms"), 1), generate_tps=round(63000/med(arm, j, "generate_ms"), 1),
        same=all(r[arm][j]["tokens"] == rounds[0]["stock"][j]["tokens"] for r in rounds)) for arm in ("stock", "exact", "fast")}) for j in range(3)]
out.write_text(json.dumps(dict(chip=chip, unit="off" if "--off" in sys.argv else "as found", model=model.name, rows=rows, rounds=rounds)))
print(chip, model.name); [print(json.dumps(r)) for r in rows]
