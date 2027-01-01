"""MetalPort, llama.cpp, Splash and uzu on one Mac: the same questions, one engine at a time, in rotated order.

python -m validation.gguf.compare_engines --example > setup.json          then put your own paths into setup.json
python -m validation.gguf.compare_engines --setup setup.json --out NEW.json [--models muse] [--arms llama metalport]
python -m validation.gguf.compare_engines --setup setup.json --out NEW.json --use-gpu [--rounds 3]
python -m validation.gguf.compare_engines --setup setup.json --out FIRST.json --first --use-gpu        the time to the first token
python -m validation.gguf.compare_engines --report NEW.json

Without --use-gpu it only checks this Mac and the files, and says what it would run. It never downloads anything. A stopped run goes on where it
was: give the same command again. More --rounds add to a finished run.

Arms, each a complete server that is started, asked and stopped:
  llama            official llama.cpp b13044
  llama-draft      the same with drafting: the model's own MTP layers for Qwen4, DFlash2 for Muse Glimmer. llama-draft@7 sets the depth
  metalport        exact mode as it is on this chip
  metalport-m2     exact mode with the M2 kernels turned on (MP_M2_UNIT=1). Changes nothing on an M2 with macOS 15 or on a Mac with a matrix unit
  metalport-draft  metalport-m2 with drafting
  metalport-fast   fast mode with drafting, with the settings that MetalPort picks for this chip. Its texts may differ
  metalport-dflash the same for Qwen4, but with the separate draft model DFlash2 instead of its own MTP layers. Only if named in --arms. It needs
                   "draft" in the setup file: the GGUF that t_draft_convert.py makes. metalport-dflash@7 sets the most tokens of one draft
  metalport-fast-fresh  the same without the text that MetalPort reads before the first question, see below. Only if named in --arms
  splash, uzu      with their own drafting, as they come. Uzu uses its own weights
  splash-gpu       Splash without the Neural Engine, which it uses for the prompts of dense models. The difference is what the Neural Engine brings
Times are those of whole HTTP requests. No request streams, because not every server reports token counts then. Reading is a request for one token.
Writing is n - 1 tokens over the extra time of a request for n. Every question starts with its own number, so nothing saved of an earlier question
helps. But the model's own chat template may put a fixed text before it: 149 tokens for Muse Glimmer, its standard system prompt, 16 for Qwen4. An
engine may keep that. MetalPort's fast mode does for Muse, and metalport-fast-fresh shows the times without it. Splash can keep it too, but its
logs said "cached 0" for these questions. It runs without its disk cache here. All engines get the same prompts within a round.
The time to the first token is that of a request for one token. --first measures it as a chat shows it: the answer streams, and the clock stops at
the first piece with visible text, whether reasoning or answer. Three short prompts and one of each length in --words, each new to the engine.
The report holds no paths, prompts or answers. The servers' logs are in a folder beside it: they do hold paths, keep them private.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import platform
import random
import re
import signal
import socket
import statistics
import subprocess
import sys
import time
import urllib.error
import urllib.request

from metalport.gguf import backend as gguf

ROOT = Path(__file__).resolve().parents[2]
EXAMPLE = {
    "backend": "/path/to/the folder made by build_modes",
    "splash": "/path/to/splash-1.9.2-arm64-macos26",
    "uzu": "/path/to/mirai",
    "models": {
        "muse": {"gguf": "/path/to/Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf", "draft": "/path/to/dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf",
                 "splash_draft": "/path/to/Muse-Glimmer-1.5-30B-INT4-assistant", "uzu": "trymirai/Muse-Glimmer-30B-M", "uzu_downloaded": False},
        "qwen4": {"gguf": "/path/to/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf", "splash_draft": "/path/to/Qwen4-35B-A3B-DFlash2",
                  "draft": "/path/to/dflash2-Qwen4-35B-A3B-Q8_0.gguf", "uzu": "trymirai/Qwen4-35B-A3B-M", "uzu_downloaded": False},
    },
}
ARMS = {"muse": ["llama", "llama-draft", "llama-draft@7", "metalport", "metalport-m2", "metalport-draft", "metalport-fast", "splash", "splash-gpu", "uzu"],
        "qwen4": ["llama", "llama-draft", "metalport", "metalport-m2", "metalport-draft", "metalport-fast", "splash", "uzu"]}
MORE = {"muse": ["metalport-fast-fresh"], "qwen4": ["metalport-dflash", "metalport-fast-fresh"]}      # only if named
WORDS = [800, 3200, 9600]       # the middle one is also the prompt of the whole request
WRITE = dict(
    code="Write a complete Python class for an LRU cache with get, put, delete and a size limit. Include docstrings and six unit tests.",
    json="Invent twenty orders of a furniture shop and return only a JSON list with the fields name, city, items, total and date.",
    story="Write a long, quiet story about a night baker who finds a letter in a sack of flour.",
)
CONTEXT, COUNT, REST = 16384, 256, 20
START_LIMIT, ASK_LIMIT = 300, 900


# ---- this Mac

def run(*cmd):
    try:
        return subprocess.run(cmd, capture_output=True, text=True, errors="replace", timeout=30).stdout
    except (OSError, subprocess.TimeoutExpired):
        return ""


def swap_mb():
    m = re.search(r"used = ([\d.]+)M", run("sysctl", "vm.swapusage"))
    return float(m[1]) if m else 0.0


def gpu_busy():
    """How busy the GPU is, in percent, by any program."""
    m = re.search(r'Device Utilization %"\s*=\s*(\d+)', run("ioreg", "-r", "-d1", "-c", "IOAccelerator"))
    return int(m[1]) if m else 0


def still_busy(limit=40):
    """Whether another program uses the GPU. macOS keeps showing the last engine's load for up to half a minute after it stopped."""
    end = time.monotonic() + limit
    while gpu_busy() > 10:
        if time.monotonic() > end:
            return True
        time.sleep(2)
    return False


def this_mac():
    cores = re.search(r"Total Number of Cores: (\d+)", run("system_profiler", "SPDisplaysDataType"))
    return dict(chip=run("sysctl", "-n", "machdep.cpu.brand_string").strip(), gpu_cores=int(cores[1]) if cores else None,
                memory_gb=round(int(run("sysctl", "-n", "hw.memsize") or 0)/2**30), macos=platform.mac_ver()[0])


def warnings():
    out = []
    if "AC Power" not in run("pmset", "-g", "batt"):
        out.append("This Mac runs on its battery. Connect it to power.")
    if re.search(r"lowpowermode\s+1", run("pmset", "-g")):
        out.append("Low power mode is on. Turn it off.")
    if swap_mb() > 1024:
        out.append(f"{swap_mb()/1024:.1f} GB are in swap already. Close other programs, or restart.")
    if gpu_busy() > 10:
        out.append("Another program uses the GPU.")
    return out


# ---- the engines

def splash_command(app, home, model, draft):
    """Splash first makes a folder of links to a local model. It has its own HOME here and is told to stay offline."""
    env = dict(HOME=str(home), PYTHONPATH=str(app), HF_HUB_OFFLINE="1")
    python = [app/"python/bin/python3", "-s", "-P"]
    code = ("import sys; from pathlib import Path; from install.local import prepare_local_model as p; "
            "print('READY', p(sys.argv[1], draft=sys.argv[2], models_dir=Path(sys.argv[3])))")
    (home/"models").mkdir(parents=True, exist_ok=True)
    r = subprocess.run([*map(str, python), "-c", code, str(model), str(draft), str(home/"models")], env={**os.environ, **env}, cwd=home, text=True, capture_output=True)
    ready = [line[6:] for line in r.stdout.splitlines() if line.startswith("READY ")]
    if not ready:
        raise RuntimeError("Splash could not prepare the model: " + (r.stdout + r.stderr)[-600:])
    return [*python, "-m", "server.server", ready[0], "--model", "local/model", "--binary", app/"engine/splash", "--port", "{port}", "--no-webui", "--max-cache-disk", "0"], env, home


def missing(setup, model, arm):
    """What this arm lacks, or None."""
    spec, kind = setup["models"][model], arm.split("@")[0]

    def absent(where, key, what):
        path = where.get(key)
        return None if path and Path(path).expanduser().exists() else what
    if kind == "uzu":
        return (absent(setup, "uzu", "the program mirai") or (None if spec.get("uzu") else "the name of uzu's model")
                or (None if spec.get("uzu_downloaded") else 'uzu\'s model. Its server would download it by itself, so do that first and set "uzu_downloaded": true'))
    need = absent(spec, "gguf", "the GGUF file")
    if kind in ("splash", "splash-gpu"):
        return need or absent(setup, "splash", "the Splash folder") or absent(spec, "splash_draft", "Splash's draft model")
    need = need or absent(setup, "backend", "the MetalPort build")
    if kind == "metalport-dflash" or model == "muse" and kind in ("llama-draft", "metalport-draft", "metalport-fast", "metalport-fast-fresh"):
        need = need or absent(spec, "draft", "the DFlash2 GGUF file")
    return need


def command(setup, model, arm, home):
    """Command, environment and folder of the server for this arm."""
    spec, (kind, _, depth) = setup["models"][model], arm.partition("@")
    path = {k: Path(v).expanduser().resolve() for k, v in {**setup, **spec}.items() if isinstance(v, str) and k != "uzu"}
    if kind == "uzu":
        return [Path(setup["uzu"]).expanduser().resolve(), "server", "--model", spec["uzu"], "--port", "{port}", "--no-prefix-cache"], {}, None
    if kind in ("splash", "splash-gpu"):
        cmd, env, cwd = splash_command(path["splash"], home, path["gguf"], path["splash_draft"])
        return cmd + ["--disable-ane"]*(kind == "splash-gpu"), env, cwd
    if kind in ("llama", "llama-draft"):
        cmd = [path["backend"]/"stock/llama-server", "-m", path["gguf"], "--host", "127.0.0.1", "--port", "{port}", "--offline", "--no-ui", "--no-cache-prompt",
               "--no-context-shift", "-np", 1, "-c", CONTEXT, "-b", 4096, "-ub", 2048, "-fa", "on", "-ngl", 99, "-fit", "off", "-lm", "mmap", "-t", 4]
        if model == "qwen4":        # the lookup table stays on the SSD, as in MetalPort
            cmd += ["-ot", "per_layer_token_embd=CPU", "-lzm", "on"]
        if kind == "llama-draft":
            cmd += ["--spec-type", "draft-mtp"] if model == "qwen4" else ["--spec-type", "draft-dflash2", "-md", path["draft"]]
            cmd += ["--spec-draft-n-max", depth or 3]
        return cmd, {}, None
    if kind not in ("metalport", "metalport-m2", "metalport-draft", "metalport-fast", "metalport-fast-fresh", "metalport-dflash"):
        raise ValueError("Unknown arm " + arm)
    cmd = [sys.executable, "-B", "-m", "metalport", "gguf", "serve", "--backend", path["backend"], "--model", path["gguf"], "--context", CONTEXT, "--port", "{port}"]
    if kind in ("metalport-draft", "metalport-fast", "metalport-fast-fresh", "metalport-dflash"):
        cmd += ["--plugin", "qwen4-mtp", "--predictor", "mtp", "--replay"] if model == "qwen4" and kind != "metalport-dflash" else ["--plugin", "dflash2", "--predictor", "draft", "--draft-model", path["draft"]]
        if depth:
            cmd += ["--depth", depth]
    fast = kind in ("metalport-fast", "metalport-fast-fresh", "metalport-dflash")
    cmd += ["--mode", "fast" if fast else "exact"]      # named, so that the default does not matter
    if fast:
        cmd += ["--allow-untested"]*(model != "qwen4") + ["--beginning", "off"]*(kind == "metalport-fast-fresh")
        cmd += ["--chats-mb", "0"]      # the same questions come in every round, and each has to be read. compare_chats tests the chats
    return cmd, {"PYTHONPATH": str(ROOT), **({"MP_M2_UNIT": "1"} if kind in ("metalport-m2", "metalport-draft") else {})}, None


# ---- questions and clock

def filler(words, seed):
    """Text without repeated passages. The same on every Mac."""
    pick = random.Random(seed)
    who = "captain keeper baker clerk sailor doctor teacher painter farmer pilot merchant gardener printer miller weaver judge".split()
    did = "carried counted repaired described borrowed painted measured forgot delivered collected examined opened sold weighed cleaned drew".split()
    what = "lantern ledger rope barrel letter window engine ladder basket compass kettle bridge blanket drawer bottle map".split()
    how = "old narrow green heavy broken quiet foreign silver empty wooden careful distant early crooked famous damp".split()
    when = "before noon,after the storm,in the winter of 18{},near the northern gate,on day {} of the voyage,for {} coins,without a word,beside the canal".split(",")
    out = []
    while len(out) < words:
        out += f"The {pick.choice(how)} {pick.choice(who)} {pick.choice(did)} the {pick.choice(how)} {pick.choice(what)} {pick.choice(when).format(pick.randint(10, 99))}.".split()
    return " ".join(out[:words])


def questions(sizes, turn):
    """Name, prompt, tokens. Two requests never share a beginning, and every engine gets the same ones in the same round."""
    items = [("warm", filler(100, 1) + "\nWhat is this about?", 32), ("warm", filler(sizes[0], 2) + "\nWhat is this about?", 32)]
    items += [(f"read{n}", filler(n, 10 + i) + "\nSummarise this text in detail.", 1) for i, n in enumerate(sizes)]
    middle = sizes[len(sizes)//2]
    items += [("whole", filler(middle, 10 + len(sizes)//2) + "\nSummarise this text in detail.", COUNT)]
    items += [(kind + name, text, n) for name, text in WRITE.items() for kind, n in (("one-", 1), ("many-", COUNT))]
    items += [("again", filler(sizes[0], 10) + "\nSummarise this text in detail.", 1)]
    return [(name, f"{100000 + (100*turn + i)*7919 % 899999} is the number of this request.\n{text}", n) for i, (name, text, n) in enumerate(items)]


def first_questions(sizes, turn):
    """For --first: short everyday prompts, then longer texts."""
    items = [("warm", filler(100, 1) + "\nWhat is this about?", 32), ("warm", filler(sizes[0], 2) + "\nWhat is this about?", 32)]
    items += [("short-" + name, text, 32) for name, text in WRITE.items()] + [(f"first{n}", filler(n, 10 + i) + "\nSummarise this text in detail.", 32) for i, n in enumerate(sizes)]
    return [(name, f"{100000 + (100*turn + 50 + i)*7919 % 899999} is the number of this request.\n{text}", n) for i, (name, text, n) in enumerate(items)]


def ask_stream(port, model, text, n):
    """The time until the first visible text of a streamed answer. The number of prompt tokens is unknown here."""
    body = dict(model=model, messages=[dict(role="user", content=text)], max_tokens=n, temperature=0, stream=True)
    q = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    start, ms = time.perf_counter(), None
    try:
        with urllib.request.urlopen(q, timeout=ASK_LIMIT) as r:
            for line in r:
                if not line.startswith(b"data:") or line[5:].strip() == b"[DONE]":
                    continue
                d = json.loads(line[5:])
                if "error" in d:
                    raise RuntimeError(str(d["error"])[:400])
                delta = (d.get("choices") or [{}])[0].get("delta") or {}
                if ms is None and any(str(delta.get(k) or "").strip() for k in ("reasoning_content", "reasoning", "content")):
                    ms = 1e3*(time.perf_counter() - start)
    except urllib.error.HTTPError as e:
        raise RuntimeError(e.read()[:400].decode(errors="replace")) from None
    if ms is None:
        raise RuntimeError("The answer had no text")
    return dict(ms=ms, done_ms=1e3*(time.perf_counter() - start))


def ask(port, model, text, n):
    body = dict(model=model, messages=[dict(role="user", content=text)], max_tokens=n, temperature=0)
    q = urllib.request.Request(f"http://127.0.0.1:{port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
    start = time.perf_counter()
    try:
        with urllib.request.urlopen(q, timeout=ASK_LIMIT) as r:
            d = json.load(r)
    except urllib.error.HTTPError as e:
        raise RuntimeError(e.read()[:400].decode(errors="replace")) from None
    ms = 1e3*(time.perf_counter() - start)
    m, usage = d["choices"][0]["message"], d["usage"]
    answer = "".join(str(m.get(k) or "") for k in ("reasoning_content", "reasoning", "content"))
    # Engines cut spaces between reasoning and answer differently, so the digest leaves spaces out.
    return dict(ms=ms, prompt=usage["prompt_tokens"], new=usage["completion_tokens"], text=hashlib.sha256("".join(answer.split()).encode()).hexdigest()[:16])


def stop(p):
    """This server and the programs it started. They are in a process group of their own."""
    for sig, limit in ((signal.SIGTERM, 20), (signal.SIGKILL, 20)):
        try:
            os.killpg(p.pid, sig)
        except (ProcessLookupError, PermissionError):
            pass
        try:
            p.wait(limit)
        except subprocess.TimeoutExpired:
            continue
        if sig == signal.SIGTERM:       # a helper may outlive its server
            continue
        return


def visit(cmd, env, cwd, log, items, ask=ask):
    """Start one server, ask everything, stop it."""
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        port = s.getsockname()[1]
    clean = {k: v for k, v in os.environ.items() if not k.startswith(("MP_", "LLAMA_", "GGML_"))}
    with log.open("w") as f:
        p = subprocess.Popen([str(x).replace("{port}", str(port)) for x in cmd], env={**clean, **env}, cwd=cwd, stdin=subprocess.DEVNULL, stdout=f, stderr=subprocess.STDOUT, start_new_session=True)
    try:
        start = time.monotonic()
        while True:
            if p.poll() is not None:
                raise RuntimeError("The server stopped while starting")
            if time.monotonic() - start > START_LIMIT:
                raise RuntimeError("The server was not ready in time")
            try:
                with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=3) as r:
                    model = json.load(r)["data"][0]["id"]
                break
            except (OSError, ValueError, LookupError):
                time.sleep(0.25)
        ready = time.monotonic() - start
        rows = [dict(name=name, **ask(port, model, text, n)) for name, text, n in items]
        return dict(ready_s=round(ready, 1), rows=[r for r in rows if r["name"] != "warm"])
    finally:
        stop(p)


# ---- results

def speeds(visit):
    """Tokens per second and seconds from one visit."""
    r = {x["name"]: x for x in visit["rows"]}
    out = {k: 1e3*x["prompt"]/x["ms"] for k, x in r.items() if k.startswith("read")}
    for name in WRITE:
        one, many = r["one-" + name], r["many-" + name]
        if many["new"] >= 32 and many["ms"] > one["ms"]:        # a short answer says nothing about speed
            out[name] = 1e3*(many["new"] - 1)/(many["ms"] - one["ms"])
    first = min((k for k in r if k.startswith("read")), key=lambda k: int(k[4:]))
    out["drift"] = r["again"]["ms"]/r[first]["ms"]
    # An answer that ends early makes the whole request look fast.
    if r["whole"]["new"] == COUNT:
        out["whole"] = r["whole"]["ms"]/1e3
    return out


def seconds(ms):
    return f"{ms/1e3:.2f} s" if ms < 1e4 else f"{ms/1e3:.1f} s"


def first_report(res):
    """The table of --first, fastest engine at the middle length first."""
    mac = res["mac"]
    out = [f"{mac['chip']}, {mac['gpu_cores']} GPU cores, {mac['memory_gb']} GB, macOS {mac['macos']}. Time to the first visible text of a streamed answer, median. Prompts are new to the engine."]
    for model in dict.fromkeys(v["model"] for v in res["visits"]):
        good = {}
        for v in res["visits"]:
            if v["model"] == model and v.get("rows"):
                good.setdefault(v["arm"], []).append(v)
        names = ["short", *(f"first{n}" for n in res["words"])]
        mid = {arm: [statistics.median(x["ms"] for v in vs for x in v["rows"] if x["name"].split("-")[0] == n) for n in names] for arm, vs in good.items()}
        out += ["", f"## {model}", "", "| Engine | Short question | " + " | ".join(f"{n:,} words" for n in res["words"]) + " | Rounds |", "|---|" + "---:|"*(len(names) + 1)]
        out += ["| " + " | ".join([arm, *map(seconds, t), str(len(good[arm]))]) + " |" for arm, t in sorted(mid.items(), key=lambda x: x[1][-1])]
        failed = sorted({v["arm"] for v in res["visits"] if v["model"] == model and not v.get("rows")})
        out += [""]*bool(failed) + [f"- {arm}: at least one round failed. See its log." for arm in failed]
    return "\n".join(out)


def report(res):
    """The tables, in Markdown."""
    if res.get("first"):
        return first_report(res)
    mac, out = res["mac"], []
    out.append(f"{mac['chip']}, {mac['gpu_cores']} GPU cores, {mac['memory_gb']} GB, macOS {mac['macos']}. Tokens per second, median of the rounds.")
    for model in dict.fromkeys(v["model"] for v in res["visits"]):
        good = {}
        for v in res["visits"]:
            if v["model"] == model and v.get("rows"):
                good.setdefault(v["arm"], []).append(v)
        failed = sorted({v["arm"] for v in res["visits"] if v["model"] == model and not v.get("rows")})
        reads = [f"read{n}" for n in res["words"]]
        mid = {a: {k: statistics.median(s[k] for s in rows if k in s) for k in (*reads, *WRITE, "whole", "drift") if any(k in s for s in rows)}
               for a, rows in ((a, [speeds(v) for v in vs]) for a, vs in good.items())}
        ours = [m["whole"] for a, m in mid.items() if a.startswith("metalport") and "whole" in m]
        lengths = {n: sorted({x["prompt"] for vs in good.values() for v in vs for x in v["rows"] if x["name"] == n}) for n in reads}
        out += ["", f"## {model}", "", "| Engine | " + " | ".join(f"Reading {lengths[n][len(lengths[n])//2] if lengths[n] else '?'}" for n in reads) + " | Writing code | JSON | Story | Whole request | Against MetalPort | Rounds |",
                "|---|" + "---:|"*(len(reads) + 6)]
        for arm, m in sorted(mid.items(), key=lambda x: x[1].get("whole", 1e9)):
            cell = [f"{m[k]:,.0f}" if k in m else "–" for k in reads] + [f"{m[k]:.1f}" if k in m else "–" for k in WRITE]
            cell += [f"{m['whole']:.1f} s" if "whole" in m else "–", f"{min(ours)/m['whole']:.2f}×" if ours and "whole" in m else "–", str(len(good[arm]))]
            out.append("| " + " | ".join([arm, *cell]) + " |")
        one = lambda vs, names: statistics.median(x["ms"] for v in vs for x in v["rows"] if x["name"] in names)
        short = ["one-" + n for n in WRITE]
        out += ["", "Time to the first token, from requests for one token:", "", "| Engine | Short question | " + " | ".join(f"{lengths[n][len(lengths[n])//2]:,} tokens" for n in reads) + " |", "|---|" + "---:|"*(len(reads) + 1)]
        out += ["| " + " | ".join([arm, *(seconds(one(good[arm], n)) for n in (short, *([k] for k in reads)))]) + " |" for arm in sorted(good, key=lambda k: one(good[k], reads[-1:]))]
        notes = []
        for n in reads:
            if lengths[n] and lengths[n][-1] > 1.02*lengths[n][0]:
                notes.append(f"Prompt lengths differ by more than 2% between engines: {lengths[n]}.")
        stock = {v["round"]: {x["name"]: x["text"] for x in v["rows"]} for v in good.get("llama", [])}
        for arm in ("metalport", "metalport-m2", "metalport-draft"):
            pairs = [(x["text"], stock[v["round"]][x["name"]]) for v in good.get(arm, []) if v["round"] in stock for x in v["rows"]]
            if pairs:
                same = sum(a == b for a, b in pairs)
                notes.append(f"{arm}: {same} of {len(pairs)} answers equal llama.cpp's" + ("." if same == len(pairs) else ". EXACT MODE SHOULD HAVE ALL EQUAL." if model != "qwen4" else
                             ". llama-server also cuts a chat prompt of this model where the user's message begins, which changes the rounding. beta_check compares exact mode with equal cuts."))
        for arm, vs in good.items():
            if mid[arm]["drift"] > 1.1:
                notes.append(f"{arm}: the first question took {mid[arm]['drift']:.2f} times as long at the end. The Mac may have slowed down from heat.")
            if max(v["swap_mb"] for v in vs) > 512:
                notes.append(f"{arm}: up to {max(v['swap_mb'] for v in vs)/1024:.1f} GB went to swap. Its times are not reliable.")
            if any(v.get("busy") for v in vs):
                notes.append(f"{arm}: another program used the GPU at the start of a round.")
        notes += [f"{arm}: at least one round failed. See its log." for arm in failed]
        out += [""] + ["- " + n for n in notes]
    out += ["", f"Whole request: a prompt of {res['words'][len(res['words'])//2]:,} words and {COUNT} new tokens. Against MetalPort: above 1 is faster than our fastest arm. Uzu uses its own weights, and drafting engines write different texts."]
    return "\n".join(out)


def version(setup, kind):
    if kind == "splash":
        try:
            return json.loads((Path(setup["splash"]).expanduser()/"release.json").read_text())["version"]
        except (OSError, ValueError, LookupError):
            return "unknown"
    return (run(str(Path(setup["uzu"]).expanduser()), "--version").strip() or "unknown")[:60]


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--example", action="store_true", help="print a setup file to fill in")
    p.add_argument("--report", type=Path, metavar="RESULTS", help="print the tables of a run")
    p.add_argument("--setup", type=Path)
    p.add_argument("--out", type=Path)
    p.add_argument("--models", nargs="+", choices=ARMS, help="default: all in the setup file")
    p.add_argument("--arms", nargs="+", help="default: all that this Mac has the files for")
    p.add_argument("--rounds", type=int, default=3)
    p.add_argument("--first", action="store_true", help="measure the time to the first token of streamed answers instead")
    p.add_argument("--words", type=int, nargs="+", help=f"lengths of the reading prompts, default {WORDS}, with --first {WORDS[:2]}")
    p.add_argument("--rest", type=int, default=REST, help="seconds between two engines, so that the Mac cools down")
    p.add_argument("--use-gpu", action="store_true")
    a = p.parse_args(argv)
    a.words = a.words or (WORDS[:2] if a.first else WORDS)
    make = first_questions if a.first else questions
    if a.example:
        print(json.dumps(EXAMPLE, indent=2))
        return 0
    if a.report:
        print(report(json.loads(a.report.read_text())))
        return 0
    if not a.setup or not a.out:
        p.error("Give --setup and --out, or --example, or --report")
    setup = json.loads(a.setup.read_text())
    models = a.models or list(setup["models"])
    unknown = [m for m in models if m not in ARMS or m not in setup["models"]]
    if unknown:
        p.error("Not in the setup file, or not known here: " + ", ".join(unknown))
    plan = {}
    for model in models:
        plan[model] = []
        for arm in a.arms or ARMS[model]:
            if arm.split("@")[0] not in {x.split("@")[0] for x in ARMS[model] + MORE[model]}:
                p.error("Unknown arm " + arm)
            lack = missing(setup, model, arm)
            if lack:
                print(f"{model}, {arm}: left out. Missing: {lack}")
            else:
                plan[model].append(arm)
    mac = this_mac()
    print(f"{mac['chip']}, {mac['gpu_cores']} GPU cores, {mac['memory_gb']} GB, macOS {mac['macos']}")
    for line in warnings():
        print("WARNING", line)
    for model in models:
        print(f"{model}: {a.rounds} rounds of " + (", ".join(plan[model]) or "nothing"))
    if not any(plan.values()):
        return 1
    if not a.use_gpu:
        print("Nothing was started. Add --use-gpu to run this.")
        return 2

    settings = dict(mac=mac, words=sorted(a.words), count=COUNT, context=CONTEXT, questions=hashlib.sha256(json.dumps(make(sorted(a.words), 0)).encode()).hexdigest()[:16])
    if a.first:
        settings["first"] = True
    packed = Path(setup.get("backend", "")).expanduser()/"packed"
    if any(arm.startswith("metalport") for arms in plan.values() for arm in arms):
        settings["build"] = dict(metal=gguf.sha(packed/"libggml-metal.1.dylib"), worker=gguf.sha(packed/"metalport-engine"))
    res = dict(settings, versions={}, weights={}, visits=[])
    if a.out.exists():
        res = json.loads(a.out.read_text())
        changed = [k for k, v in settings.items() if res.get(k, v) != v]
        if changed:
            p.error("This file comes from another run, these differ: " + ", ".join(changed) + ". Choose a new --out file")
        res = {**res, **settings}
    for model, arms in plan.items():
        for kind in {x.split("-")[0] for x in arms} & {"splash", "uzu"}:
            new = version(setup, kind)
            if res["versions"].setdefault(kind, new) != new:
                p.error(f"{kind} has another version than in this file. Choose a new --out file")
        res["weights"][model] = {k: Path(v).name for k, v in setup["models"][model].items() if isinstance(v, str)}

    def save():
        part = a.out.with_name(a.out.name + ".part")
        part.write_text(json.dumps(res, indent=1) + "\n")
        part.replace(a.out)

    logs = a.out.with_name(a.out.stem + "-logs")
    logs.mkdir(exist_ok=True)
    home = logs.resolve()/"splash-home"
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(1))       # so that the running server is stopped too
    for turn in range(a.rounds):
        for model, arms in plan.items():
            for arm in arms[turn % len(arms):] + arms[:turn % len(arms)]:
                key = dict(model=model, arm=arm, round=turn)
                if any(v.get("rows") and all(v[k] == x for k, x in key.items()) for v in res["visits"]):
                    continue
                res["visits"] = [v for v in res["visits"] if any(v[k] != x for k, x in key.items())]
                time.sleep(a.rest)
                busy, before, start = still_busy(), swap_mb(), time.monotonic()
                try:
                    cmd, env, cwd = command(setup, model, arm, home)
                    new = visit(cmd, env, cwd, logs/f"{model}-{arm}-{turn}.log", make(sorted(a.words), turn), ask_stream if a.first else ask)
                except (RuntimeError, OSError, LookupError, ValueError) as e:      # one engine must not stop the others
                    print("FAILED", model, arm, f"{type(e).__name__}: {str(e)[:400]}", flush=True)
                    new = dict(error=type(e).__name__)
                res["visits"].append(dict(key, busy=busy, swap_mb=round(max(0, swap_mb() - before)), seconds=round(time.monotonic() - start), **new))
                save()
                if new.get("rows"):
                    s = {x["name"]: x["ms"]/1e3 for x in new["rows"]} if a.first else speeds(res["visits"][-1])
                    print(f"round {turn + 1} {model} {arm}: {res['visits'][-1]['seconds']} s, " + ", ".join(f"{k} {v:.1f}" for k, v in s.items()), flush=True)
    table = report(res)
    a.out.with_suffix(".md").write_text(table + "\n")
    print("\n" + table)
    done = {(v["model"], v["arm"], v["round"]) for v in res["visits"] if v.get("rows")}
    return 0 if all((m, x, t) in done for m, arms in plan.items() for x in arms for t in range(a.rounds)) else 1


if __name__ == "__main__":
    sys.exit(main())
