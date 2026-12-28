"""DFlash2 drafting against direct generation and official llama-server, on the same token IDs. Needs the GPU.

python t_muse_draft.py OUT.json --model TARGET.gguf --draft DRAFT.gguf --worker DIR [--stock DIR] [options]

--worker DIR   folder with metalport-engine and its libraries
--stock DIR    folder with the official llama-server. Adds the server arms
--arms LIST    of direct (a worker without the draft model, if asked for alone), draft, fixed (always the full depth), server, server-draft. Default: all that can run
--prompts LIST of code, extract, summary, reason, story, source. Default: all
--tokens 160 --rounds 1 --depth 15 --block 0 --context 4096 --batch 0 --sure 0 --costs "draft,feed,one row,..."
               --block is the rows of one draft pass, 0 = as trained
--steady -1    1: check all of up to 7 tokens, 0: the depth rule chooses, -1: as the chip's default
--repeat 1     ask each prompt this many times in a row, to see slow repeats
--trace        record every draft with its probabilities
--audit        also compare the hash of all scores with direct generation (slower, not timed)
--swap 1000    stop when swap grows by this many MB
--limit 0      stop after this many seconds, 0 = never
--wait         start once nobody used this Mac for five minutes and the GPU was quiet for 15 s

Results are added to OUT.json, so arms and rounds can run in separate short jobs. --show only prints OUT.json. Speed is (n - 1) tokens over generation time as
each engine reports it. Energy is the GPU's own counter over the whole request, prompt included.
"""
import argparse, ctypes, ctypes.util, json, os, re, signal, socket, statistics, subprocess, sys, threading, time, urllib.request
from pathlib import Path

PROMPTS = dict(
    code="Write a Python class for an LRU cache with get, put and a size limit. Include docstrings and three unit tests.",
    extract="Turn this into JSON with the fields name, city, items and total: Mara Lindqvist from Uppsala ordered two lamps at 45 each, a desk for 210 and four hooks at 3.50 each. Oskar Berg from Lund ordered one chair for 89 and a rug for 120.",
    summary="Summarise in five bullet points why coral reefs matter, what threatens them and what can be done. Keep every bullet under twenty words.",
    reason="A train leaves at 09:40 and arrives at 13:05 after two stops of 7 and 12 minutes. It covers 246 km. What is its average speed while moving? Show the steps.",
    story="Write the opening of a quiet short story about a night baker who finds a letter in a sack of flour.",
    source="Return this file with type hints added to every function. Change nothing else.\n\n" + Path(__file__).read_text().split("# --- end of excerpt")[0][-3500:])


def number(cls, key):
    text = subprocess.check_output(["ioreg", "-r", "-d1", "-c", cls], text=True, errors="replace")
    m = re.search(re.escape(key) + r'"\s*=\s*(\d+)', text)
    return int(m[1]) if m else 0


def wait_until_quiet(limit=8 * 3600):
    good, end = 0, time.time() + limit
    while good < 5:
        if time.time() > end:
            raise SystemExit("this Mac was never quiet")
        idle = number("IOHIDSystem", "HIDIdleTime") / 1e9
        good = good + 1 if idle > 300 and number("IOAccelerator", "Device Utilization %") < 10 else 0
        time.sleep(3)


def swap_mb():
    return float(re.search(r"used = ([\d.]+)M", subprocess.check_output(["sysctl", "vm.swapusage"], text=True))[1])
# --- end of excerpt


class Energy:
    """GPU energy in joules from macOS's IOReport counters. No admin rights. None where they are missing."""

    def __init__(self):
        try:
            cf, io = ctypes.CDLL(ctypes.util.find_library("CoreFoundation")), ctypes.CDLL("/usr/lib/libIOReport.dylib")
            P = ctypes.c_void_p

            def bind(lib, name, result, *args):
                f = getattr(lib, name)
                f.restype, f.argtypes = result, list(args)
                return f

            string = bind(cf, "CFStringCreateWithCString", P, P, ctypes.c_char_p, ctypes.c_uint32)
            self.text = bind(cf, "CFStringGetCString", ctypes.c_bool, P, ctypes.c_char_p, ctypes.c_long, ctypes.c_uint32)
            copy = bind(cf, "CFDictionaryCreateMutableCopy", P, P, ctypes.c_long, P)
            self.get = bind(cf, "CFDictionaryGetValue", P, P, P)
            self.count, self.at = bind(cf, "CFArrayGetCount", ctypes.c_long, P), bind(cf, "CFArrayGetValueAtIndex", P, P, ctypes.c_long)
            group = bind(io, "IOReportCopyChannelsInGroup", P, P, P, *[ctypes.c_uint64] * 3)
            subscribe = bind(io, "IOReportCreateSubscription", P, P, P, ctypes.POINTER(P), ctypes.c_uint64, P)
            self.sample = bind(io, "IOReportCreateSamples", P, P, P, P)
            self.delta = bind(io, "IOReportCreateSamplesDelta", P, P, P, P)
            self.name, self.unit = bind(io, "IOReportChannelGetChannelName", P, P), bind(io, "IOReportChannelGetUnitLabel", P, P)
            self.value = bind(io, "IOReportSimpleGetIntegerValue", ctypes.c_int64, P, ctypes.c_int)
            self.key = string(None, b"IOReportChannels", 0x08000100)
            found = group(string(None, b"Energy Model", 0x08000100), None, 0, 0, 0)
            channels, self.out = copy(None, 0, found), P()
            self.sub = subscribe(None, channels, ctypes.byref(self.out), 0, None)
            self.ok = bool(self.sub)
        except (OSError, AttributeError):
            self.ok = False

    def read(self):
        return self.sample(self.sub, self.out, None) if self.ok else None

    def between(self, a, b):
        if not self.ok:
            return None

        def label(x):
            buf = ctypes.create_string_buffer(128)
            return buf.value.decode().strip() if x and self.text(x, buf, 128, 0x08000100) else ""

        rows = self.get(self.delta(a, b, None), self.key)
        for i in range(self.count(rows)):
            c = self.at(rows, i)
            if label(self.name(c)) == "GPU Energy":
                return self.value(c, 0) * {"nJ": 1e-9, "uJ": 1e-6, "mJ": 1e-3, "J": 1.0}[label(self.unit(c))]
        return None


class Worker:
    def __init__(self, a, group):
        fixed, plugin = "fixed" in group, "none" if group == ["direct"] and not a.audit else "dflash2"
        env = {k: v for k, v in os.environ.items() if not k.startswith(("MP_", "LLAMA_"))}
        env.update(MP_DRAFT_MODEL=str(a.draft), MP_DRAFT_SURE=str(a.sure), MP_DRAFT_FIXED=str(int(fixed)))
        metal = (a.worker / "libggml-metal.1.dylib").read_bytes() if (a.worker / "libggml-metal.1.dylib").exists() else b""
        for mark, name in ((b"MP_LIVE_PLANES", "MP_LIVE_PLANES"), (b"mp_prepare_q8", "MP_LOAD_PLANES")):
            if mark in metal:       # as metalport.gguf.engine does
                env[name] = "1"
        if a.block:
            env["MP_DRAFT_BLOCK"] = str(a.block)
        if a.steady >= 0:
            env["MP_DRAFT_STEADY"] = str(a.steady)
        if a.trace:
            env["MP_DRAFT_TRACE"] = "1"
        if a.costs:
            env["MP_DRAFT_COSTS"] = a.costs
        if a.batch:
            env["MP_ENGINE_BATCH"] = str(a.batch)
        self.p = subprocess.Popen([a.worker / "metalport-engine", a.model, str(a.context), str(a.depth), plugin],
                                  stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=a.log, env=env)
        a.live.append(self.p)
        self.info = self.read()

    def read(self):
        line = self.p.stdout.readline()
        if not line:
            raise RuntimeError(f"worker stopped, code {self.p.wait()}")
        d = json.loads(line)
        if "error" in d or "invalid" in d:
            raise RuntimeError(d.get("error") or d["invalid"])
        return d

    def ask(self, n, predictor, audit=False, **prompt):
        self.p.stdin.write(json.dumps(dict(prompt, max_tokens=n, predictor=predictor, audit=audit, rounded=not audit)).encode() + b"\n")
        self.p.stdin.flush()
        r = self.read()
        s = r["stats"]
        return dict(tokens=r["tokens"], text=r["text"], tps=s["decode_tps"], prompt_ms=s["prompt_ms"], drafted=s["draft_n"], accepted=s["accepted_n"],
                    widths=s["widths"], target_ms=s["target_ms"], draft_ms=s["draft_ms"], draft=s.get("draft"), scores=r.get("scores_sha256"), ids=r["input_ids"])


class Server:
    def __init__(self, a, draft):
        with socket.socket() as s:
            s.bind(("127.0.0.1", 0))
            self.port = s.getsockname()[1]
        cmd = [a.stock / "llama-server", "-m", a.model, "-c", str(a.context), "-ngl", "99", "-fa", "on", "-np", "1", "--no-webui",
               "--host", "127.0.0.1", "--port", str(self.port)]
        if a.batch:
            cmd += ["-b", str(a.batch), "-ub", str(a.batch)]
        if draft:
            cmd += ["-md", a.draft, "-ngld", "99", "--spec-type", "draft-dflash2", "--spec-draft-n-max", str(a.depth)]
        self.p = subprocess.Popen([str(x) for x in cmd], stdin=subprocess.DEVNULL, stdout=a.log, stderr=a.log)
        a.live.append(self.p)
        end = time.time() + 240
        while True:
            if self.p.poll() is not None or time.time() > end:
                raise RuntimeError("server not ready")
            try:
                urllib.request.urlopen(f"http://127.0.0.1:{self.port}/health", timeout=3)
                return
            except OSError:
                time.sleep(0.25)

    def ask(self, n, ids):
        body = dict(prompt=ids, n_predict=n, temperature=0, top_k=1, cache_prompt=False, return_tokens=True)
        q = urllib.request.Request(f"http://127.0.0.1:{self.port}/completion", json.dumps(body).encode(), {"Content-Type": "application/json"})
        r = json.load(urllib.request.urlopen(q, timeout=600))
        t = r["timings"]
        return dict(tokens=r["tokens"], text=r["content"], tps=1e3 * (len(r["tokens"]) - 1) / max(t["predicted_ms"], 1e-3), prompt_ms=t["prompt_ms"],
                    drafted=t.get("draft_n", 0), accepted=t.get("draft_n_accepted", 0))


def stop(engine):
    if engine and engine.p.poll() is None:
        engine.p.send_signal(signal.SIGTERM)
        try:
            engine.p.wait(15)
        except subprocess.TimeoutExpired:
            engine.p.kill()
            engine.p.wait()


def same_until_end(a, b, ends):
    """Compare up to the first end token. Engines differ in whether they return it."""
    def cut(x):
        return x[:next((i for i, t in enumerate(x) if t in ends), len(x))]
    a, b = cut(a), cut(b)
    return a == b, next((i for i, (x, y) in enumerate(zip(a, b)) if x != y), min(len(a), len(b)))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    if "--show" in sys.argv:
        return report(json.loads(Path(sys.argv[1]).read_text()), {200001, 200008})
    p.add_argument("out", type=Path)
    for name in ("model", "draft", "worker"):
        p.add_argument("--" + name, type=lambda s: Path(s).resolve(), required=True)
    p.add_argument("--stock", type=lambda s: Path(s).resolve())
    p.add_argument("--arms")
    p.add_argument("--prompts", default=",".join(PROMPTS))
    for name, value in dict(tokens=160, rounds=1, depth=15, context=4096, batch=0, block=0, swap=1000, limit=0, steady=-1, repeat=1).items():
        p.add_argument("--" + name, type=int, default=value)
    p.add_argument("--sure", type=float, default=0)
    p.add_argument("--costs")
    p.add_argument("--ends", default="200001,200008", help="End token IDs, for comparing answers")
    p.add_argument("--audit", action="store_true")
    p.add_argument("--trace", action="store_true")
    p.add_argument("--wait", action="store_true")
    a = p.parse_args()
    arms = (a.arms or "direct,draft,fixed" + (",server,server-draft" if a.stock else "")).split(",")
    names, ends = a.prompts.split(","), {int(x) for x in a.ends.split(",")}
    if set(arms) - {"direct", "draft", "fixed", "server", "server-draft"} or set(names) - set(PROMPTS) or (not a.stock and any("server" in x for x in arms)):
        p.error("unknown arm or prompt, or --stock is missing")
    if a.wait:
        wait_until_quiet()
    done = json.loads(a.out.read_text()) if a.out.exists() else dict(ids={}, rows=[])
    a.log = a.out.with_suffix(".log").open("a")
    a.live, began = [], time.time()
    energy, first_swap, engine, over = Energy(), swap_mb(), None, []

    def guard():
        while not over:
            time.sleep(1)
            why = "swap grew too much" if swap_mb() - first_swap > a.swap else "time limit" if a.limit and time.time() - began > a.limit else None
            if why:
                over.append(why)
                for p in a.live:        # also an engine that is still loading
                    if p.poll() is None:
                        p.kill()

    threading.Thread(target=guard, daemon=True).start()
    groups = [[x for x in arms if x in ("direct", "draft")], ["fixed"] if "fixed" in arms else [], ["server"] if "server" in arms else [], ["server-draft"] if "server-draft" in arms else []]
    try:
        if any(n not in done["ids"] for n in names) and not groups[0]:
            raise SystemExit("run the arm direct or draft first, it prepares the token IDs")
        for group in filter(None, groups):
            if over:
                break
            engine = Server(a, group == ["server-draft"]) if "server" in group[0] else Worker(a, group)
            served = isinstance(engine, Server)
            for n in names:      # the chat template runs once, then every arm gets the same IDs
                if n not in done["ids"]:
                    done["ids"][n] = engine.ask(1, "direct", messages=[dict(role="user", content=PROMPTS[n])])["ids"]
            if served:
                engine.ask(8, done["ids"][names[0]])
            else:
                for arm in group:
                    engine.ask(8, "direct" if arm == "direct" else "mtp", ids=done["ids"][names[0]])
            for r in range(a.rounds):
                for n in names:
                    for arm in [x for x in (group if r % 2 == 0 else group[::-1]) for _ in range(a.repeat)]:
                        ids = done["ids"][n]
                        x, t = energy.read(), time.perf_counter()
                        row = engine.ask(a.tokens, ids) if served else engine.ask(a.tokens, "direct" if arm == "direct" else "mtp", ids=ids)
                        row.pop("ids", None)
                        row.update(arm=arm, prompt=n, round=r, prompt_n=len(ids), wall_ms=1e3 * (time.perf_counter() - t), joules=energy.between(x, energy.read()), swap_mb=swap_mb() - first_swap, depth=a.depth, block=a.block, sure=a.sure, steady=a.steady, worker=None if served else a.worker.name)
                        done["rows"].append(row)
                        a.out.write_text(json.dumps(done))
            if a.audit and not served:
                for n in names:
                    plain, other = (engine.ask(a.tokens, m, audit=True, ids=done["ids"][n]) for m in ("direct", "mtp"))
                    done.setdefault("audit", []).append(dict(prompt=n, arm=group[-1], tokens=plain["tokens"] == other["tokens"], scores=plain["scores"] == other["scores"], depth=a.depth, worker=a.worker.name))
                    print("AUDIT", done["audit"][-1], flush=True)
                    a.out.write_text(json.dumps(done))
            stop(engine)
            engine = None
            time.sleep(3)
    except (RuntimeError, OSError) as e:
        print("STOPPED:", over[0] if over else e, flush=True)
    finally:
        over.append("finished")
        for p in a.live:
            if p.poll() is None:
                p.terminate()
        stop(engine)
        a.out.write_text(json.dumps(done))
    report(done, ends)


def report(done, ends):
    """One line per arm and prompt: median and range over the rounds."""
    def key(r):
        return ("direct" if r["arm"] == "direct" else r["arm"], r["worker"], 0 if r["arm"] == "direct" else r["depth"], r.get("block", 0), r.get("sure", 0), r.get("steady", -1))

    rows = done["rows"]
    base = {r["prompt"]: r["tokens"] for r in reversed(rows) if r["arm"] == "direct"}
    for arm in dict.fromkeys(map(key, rows)):
        mine = [r for r in rows if key(r) == arm]
        print(f"\n{arm[0]} ({arm[1] or 'official'}, depth {arm[2]}, block {arm[3] or 'full'}, sure {arm[4]:g}{', rule' if arm[5] == 0 else ', all' if arm[5] == 1 else ''})")
        total = []
        for name in dict.fromkeys(r["prompt"] for r in mine):
            some = [r for r in mine if r["prompt"] == name and r["tps"]]
            if not some:
                continue
            speed = sorted(r["tps"] for r in some)
            mid = statistics.median(speed)
            total.append((statistics.median(len(r["tokens"]) - 1 for r in some), mid))
            x, joules = some[0], [r["joules"] / len(r["tokens"]) for r in some if r["joules"]]
            line = f"  {name:8s} {mid:6.1f} tokens/s ({speed[0]:.1f}-{speed[-1]:.1f}, {len(some)}x)  accepted {x['accepted']}/{x['drafted']}"
            cycles = sum(v for k, v in x.get("widths", {}).items() if k != "1")
            line += f"  drafted cycles {cycles}, single {x['widths'].get('1', 0)}" if x.get("widths") and arm[0] != "direct" else ""
            line += f"  {statistics.median(joules):5.2f} J/token" if joules else ""
            line += f"  request {statistics.median(r['wall_ms'] for r in some) / 1e3:.1f} s, slowest {max(r['wall_ms'] for r in some) / 1e3:.1f}"
            if name in base:
                same = [same_until_end(base[name], r["tokens"], ends) for r in some]
                line += "" if arm[0] == "direct" else "  same as direct" if all(x[0] for x in same) else f"  differs from direct at token {min(x[1] for x in same if not x[0])}"
            print(line)
        if total:
            print(f"  all      {sum(n for n, _ in total) / sum(n / v for n, v in total):6.1f} tokens/s")
        drafts = [r["draft"] for r in mine if r.get("draft")]
        if drafts:
            costs = drafts[0]["costs_ms"]
            print("  costs ms: draft %.1f, feed %.1f, rows" % tuple(costs[:2]), " ".join(f"{i + 1}:{c:.0f}" for i, c in enumerate(costs[2:])))
            if "reached" in drafts[0]:
                n, k = ([sum(d[x][i] for d in drafts) for i in range(len(drafts[0][x]))] for x in ("reached", "right"))
                print("  right at each position:", " ".join(f"{100 * b // a}%({a})" for a, b in zip(n, k) if a))


if __name__ == "__main__":
    main()
