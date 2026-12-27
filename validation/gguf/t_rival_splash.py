"""Splash 1.9.2 as a black box: start, ask, read its status, stop. Everything stays under ~/mpmax/splash, 127.0.0.1 only."""
import contextlib, fcntl, json, os, re, signal, subprocess, time, urllib.error, urllib.request
from rental import root, model, read

home = root / "splash"; app = home / "splash-1.9.2-arm64-macos26"; port = 18437
KEEP = ("metrics", "model_timing", "scheduler", "loop", "requests", "step_residual_ms", "metal", "cache", "thermal_state")
prepared = None

def locks():
    held = [(root / n).open("a") for n in ("rental.lock", "measure.lock")]
    for f in held: fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    return held
def environment(name="home"):
    for d in (name, "tmp", "models"): (home / d).mkdir(exist_ok=True)
    return dict(os.environ, HOME=str(home / name), PYTHONPATH=str(app), HF_HUB_OFFLINE="1", TMPDIR=str(home / "tmp"))
def prepare():
    global prepared
    if prepared: return prepared
    code = "import sys;from pathlib import Path;from install.local import prepare_local_model as p;print('READY',p(sys.argv[1],draft=sys.argv[2],models_dir=Path(sys.argv[3])))"
    r = subprocess.run([app / "python/bin/python3", "-s", "-P", "-c", code, str(model), str(root / "dflash2"), str(home / "models")], env=environment(), cwd=home, text=True, capture_output=True)
    found = [l[6:] for l in r.stdout.splitlines() if l.startswith("READY ")]
    if not found: raise RuntimeError(r.stdout[-1500:] + r.stderr[-2500:])
    prepared = found[0]
    return prepared
def ask(path, body=None, limit=120):
    q = urllib.request.Request(f"http://127.0.0.1:{port}{path}", None if body is None else json.dumps(body).encode(), {"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(q, timeout=limit) as r: return json.load(r)
    except urllib.error.HTTPError as e: raise RuntimeError(f"{e.code} {e.read()[:600]}")
def flat(x, at=""):
    if isinstance(x, dict):
        for k, v in x.items(): yield from flat(v, f"{at}.{k}" if at else k)
    elif isinstance(x, (int, float)) and not isinstance(x, bool): yield at, x
def status():
    s = ask("/status")
    return s
def moved(a, b):
    """Every counter that a request changed."""
    a, b = (dict(flat({k: s[k] for k in KEEP if k in s})) for s in (a, b))
    return {k: v - a.get(k, 0) for k, v in b.items() if v != a.get(k, 0)}
def complete(ids, count, detail=True, **extra):
    """A cold request. Fails if any prompt token came from the cache."""
    before = status() if detail else None
    t = time.time()
    r = ask("/v1/completions", {**dict(model="local/qwen", prompt=ids, max_tokens=count, temperature=0, ignore_eos=True, cache_salt=f"r{time.time_ns()}"), **extra})
    wall = 1000 * (time.time() - t)
    t = r["timings"]
    assert t["cache_n"] == 0 and t["prompt_n"] == (len(ids) if isinstance(ids, list) else t["prompt_n"]), t
    return dict(prompt_n=t["prompt_n"], wall_ms=wall, prompt_ms=t["prompt_ms"], decode_ms=t["predicted_ms"], out=t["predicted_n"], draft_n=t.get("draft_n"), accepted_n=t.get("draft_n_accepted"),
                cycles=((r.get("metrics") or {}).get("speculation") or {}).get("cycles"), metrics=r.get("metrics"), finish=r["choices"][0].get("finish_reason"),
                text=r["choices"][0]["text"], moved=moved(before, status()) if detail else None)
@contextlib.contextmanager
def server(options=(), name="home", fresh=False):
    """fresh: an empty HOME of our own, so that the start measures its step costs again."""
    if fresh:
        name = f"home-rival-{time.time_ns()}"   # never deleted here: a few small files each
    where, env, log = prepare(), environment(name), home / "server-rival.log"
    t = time.time()
    with log.open("w") as f:
        p = subprocess.Popen([app / "python/bin/python3", "-s", "-P", "-m", "server.server", where, "--model", "local/qwen", "--binary", str(app / "engine/splash"),
                              "--port", str(port), "--no-webui", "--max-cache-disk", "0", *options], env=env, cwd=home, stdout=f, stderr=subprocess.STDOUT)
    info = dict(options=list(options), pid=p.pid)
    try:
        for _ in range(600):
            if p.poll() is not None: raise RuntimeError("server ended")
            try: ask("/ready", limit=2); break
            except Exception: time.sleep(.2)
        else: raise RuntimeError("not ready")
        info["ready_s"] = time.time() - t
        text = log.read_text()
        info["log"] = [l for l in text.splitlines() if "Warming up" not in l and "transformers" not in l]
        info["costs"] = costs(text)
        info["footprint"] = footprint(p.pid)
        yield info
        info["footprint_end"] = footprint(p.pid)
        info["log_end"] = [l for l in log.read_text()[len(text):].splitlines()][-60:]
    except Exception:
        print("SERVER LOG", log.read_text()[-3500:], flush=True); raise
    finally:
        if p.poll() is None: p.send_signal(signal.SIGTERM)
        try: p.wait(30)
        except subprocess.TimeoutExpired: p.kill(); p.wait()
def costs(text):
    out = {}
    for lanes, rest in re.findall(r"Decode step costs of (\d+) lanes? [^:]*: ?(.*)", text):
        out[lanes] = [[int(a), int(b), float(c)] for a, b, c in (x.split(":") for x in rest.split())]
    return out
def footprint(pid):
    """Physical footprint of the server and its children, as macOS counts it."""
    kids = [pid]
    for q in kids: kids += [int(x) for x in subprocess.run(["pgrep", "-P", str(q)], text=True, capture_output=True).stdout.split()]
    out = {}
    for q in kids:
        got = subprocess.run(["footprint", "-f", "bytes", str(q)], text=True, capture_output=True).stdout
        name = subprocess.run(["ps", "-o", "comm=", "-p", str(q)], text=True, capture_output=True).stdout.strip().split("/")[-1]
        out[f"{name}-{q}"] = [l.strip() for l in got.splitlines() if "phys_footprint" in l or "Footprint:" in l]
    return out
def direct(n):
    size, count, *ids = map(int, (root / f"direct{n}" / "ids.txt").read_text().split())
    return ids[:size]
def text():
    """109,281 tokens of different fixture text, then its beginning again to 180K."""
    q = lambda k: read("t-draft-question-" + k)["input_ids"]
    t = direct(32) + q("fLong") + q("fFind") + direct(16) + q("fExplain") + q("fSummary") + q("fEdit")
    return len(t), (t + t)[:180000]
