"""MetalPort and other local engines behind one chat client, one server at a time, in rotated order.

python t_rivals.py CONFIG.json OUT.json [--wait] [--rounds N] [--words 350,1500,6000] [--tokens 256]

CONFIG maps a name to {"cmd": [... "{port}" ...], "env": {...}, "cwd": ...}. No request streams. Prompt time is a request
for one token. Generation is (n - 1) tokens over the extra time of a request for n. Every prompt starts with its own
number, so prefix caches cannot help. All engines must report the same prompt length, or the row says so.
--wait starts a server only after the GPU was quiet for 15 s and nobody used keyboard or mouse for a minute.
"""
import json, os, re, signal, socket, statistics, subprocess, sys, time, urllib.error, urllib.request
from pathlib import Path

def option(name, default): return sys.argv[sys.argv.index(name) + 1] if name in sys.argv else default
config, out = json.loads(Path(sys.argv[1]).read_text()), Path(sys.argv[2])
rounds, count = int(option("--rounds", 3)), int(option("--tokens", 256))
sizes = [int(x) for x in option("--words", "350,1500,6000").split(",")]
WORDS = ("The harbour master wrote down every ship, its cargo, the weather and the name of the captain before noon. "
         "At night the lamps were lit in order from the pier to the old customs house. ").split()

def number(cls, key):
    s = subprocess.check_output(["ioreg", "-r", "-d1", "-c", cls], text=True, errors="replace")
    m = re.search(re.escape(key) + r'"\s*=\s*(\d+)', s); return int(m[1]) if m else 0
def busy(): return number("IOAccelerator", "Device Utilization %")
def quiet(limit=6*3600):
    if "--wait" not in sys.argv: return
    good, end = 0, time.time() + limit
    while good < 5:
        if time.time() > end: raise SystemExit("this Mac was never quiet")
        good = good + 1 if number("IOHIDSystem", "HIDIdleTime")/1e9 > 60 and busy() < 10 else 0; time.sleep(3)

serial = 0
def prompt(words):
    global serial; serial += 1
    body = " ".join((WORDS*(words//len(WORDS) + 1))[:words])
    return f"{100000 + serial*7919 % 899999} is the number of this log. {body}\nWrite a long, detailed story about this harbour."
def ask(port, name, text, n):
    body = dict(model=name, messages=[dict(role="user", content=text)], max_tokens=n, temperature=0)
    q = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    t = time.perf_counter()
    try: d = json.load(urllib.request.urlopen(q, timeout=600))
    except urllib.error.HTTPError as e: raise RuntimeError(e.read()[:400])
    ms = 1e3*(time.perf_counter() - t); m = d["choices"][0]["message"]
    return dict(ms=ms, prompt=d["usage"]["prompt_tokens"], new=d["usage"]["completion_tokens"], text=(m.get("reasoning_content") or m.get("reasoning") or "") + (m.get("content") or ""))

def visit(name, spec):
    s = socket.socket(); s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]; s.close()
    log = out.with_name(f"{out.stem}-{name}.log").open("w")
    p = subprocess.Popen([str(x).replace("{port}", str(port)) for x in spec["cmd"]], env={**os.environ, **spec.get("env", {})}, cwd=spec.get("cwd"), stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL)
    try:
        t = time.time()
        while True:
            if p.poll() is not None or time.time() - t > 240: raise RuntimeError("server not ready")
            try: model = json.load(urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=3))["data"][0]["id"]; break
            except (OSError, ValueError, LookupError): time.sleep(0.25)
        model = spec.get("model", model); rows = []
        for w in (sizes[0], sizes[-1]): ask(port, model, prompt(w), 32)     # warm-up
        for w in sizes:
            one, many = ask(port, model, prompt(w), 1), ask(port, model, prompt(w), count)
            rows.append(dict(words=w, prompt=one["prompt"], new=many["new"], prompt_ms=one["ms"], total_ms=many["ms"],
                prompt_tps=1e3*one["prompt"]/one["ms"], generate_tps=1e3*(many["new"] - 1)/max(many["ms"] - one["ms"], 1e-3), text=many["text"][:400]))
        return rows
    finally:
        if p.poll() is None: p.send_signal(signal.SIGTERM)
        try: p.wait(15)
        except subprocess.TimeoutExpired: p.kill(); p.wait()

runs, names = {n: [] for n in config}, list(config)
for r in range(rounds):
    for name in names[r % len(names):] + names[:r % len(names)]:
        quiet()
        try: runs[name].append(visit(name, config[name]))
        except (RuntimeError, OSError, KeyError) as e: print("FAILED", name, repr(e)[:400], flush=True)
        out.write_text(json.dumps(dict(chip=subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip(), config=config, runs=runs)))
for i, w in enumerate(sizes):
    print(f"\n{w} words"); lengths = {v[i]["prompt"] for x in runs.values() for v in x}
    if len(lengths) > 1: print("PROMPT LENGTHS DIFFER", lengths)
    for name, x in runs.items():
        if x: print(f"{name:14} prompt {statistics.median(v[i]['prompt_tps'] for v in x):8.1f} tok/s   generate {statistics.median(v[i]['generate_tps'] for v in x):7.1f} tok/s   total {statistics.median(v[i]['total_ms'] for v in x)/1e3:6.2f} s   new {x[-1][i]['new']}   rounds {len(x)}")
