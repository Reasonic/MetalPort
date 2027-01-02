"""The choice between the two engines of fast mode with a real model, through the real server: python -m validation.gguf.t_engine_switch BACKEND MODEL DRAFT [silent | long]

BACKEND holds both (install-modes --own, or install_own). If the line of this Mac and model in modes.OWN_LINES is still off, the servers
of this trial alone have it on, and it says so. About two minutes, needs the graphics chip.
  auto      our own engine answers, and the status says so
  killed    its process is ended in the middle of an answer: this answer ends with an error, the next one comes from llama.cpp's engine, and the status says why
  broken    a kernel file is damaged: llama.cpp's engine answers from the start
  by hand   --fast-engine llama.cpp
silent, alone, also about two minutes:
            its process is halted in the middle of an answer: the server ends it after a minute, this answer ends with an error, and our own engine starts again
long, alone, one to four minutes:
            long questions are read by all parts of the chip. The first word behind about 1,100 and 3,900 tokens, with the Neural Engine and without it (CORE_LONG beyond every prompt): without a gain it fails. Qwen4 has to
            say that it is ready too, and on an M4 Max the times have a limit. Otherwise a delivery with missing models would pass, as its answers are right
At no time may two workers run, and except for that the server may never have to end a silent one. Ends with 1 if anything is wrong.
"""
import http.client
import json
import os
import random
import re
import signal
import socket
import statistics
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

ASK = "Name three uses of a hammer, one sentence each."
faults = []
PLAIN = ["-m", "metalport"]
# The same program with every line of modes.OWN_LINES on: what a line will do can be tried before it is turned on
ALL_ON = ["-c", "import sys\nfrom metalport.gguf import modes\nmodes.OWN_LINES = tuple((*line[:3], True) for line in modes.OWN_LINES)\nfrom metalport.__main__ import main\nsys.exit(main())"]
start_with = PLAIN


def check(good, what):
    print(("ok    " if good else "FAULT ") + what, flush=True)
    if not good:
        faults.append(what)


class Server:
    def __init__(self, backend, model, draft, *more, env=None):
        self.log = tempfile.TemporaryFile("w+")
        with socket.create_server(("127.0.0.1", 0)) as free:
            port = free.getsockname()[1]
        start = time.monotonic()
        self.proc = subprocess.Popen([sys.executable, *start_with, "gguf", "serve", "--backend", backend, "--model", model, "--plugin", "dflash2", "--predictor", "draft",
                                      "--draft-model", draft, "--context", "8192", "--mode", "fast", "--port", str(port), *more], stdout=subprocess.PIPE, stderr=self.log, text=True, env={**os.environ, **(env or {})})
        line = self.proc.stdout.readline()
        self.said = [line.strip()]
        self.ready = time.monotonic() - start
        found = re.search(r":(\d+)/v1", line)
        if not found:
            self.proc.wait()
            sys.exit("The server did not start: " + self.errors())
        self.port = int(found[1])
        threading.Thread(target=lambda: self.said.extend(x.strip() for x in self.proc.stdout), daemon=True).start()
        self.most, self.over = 0, threading.Event()
        threading.Thread(target=self.count, daemon=True).start()

    def workers(self):
        rows = subprocess.run(["pgrep", "-P", str(self.proc.pid), "-f", "metalport-engine"], capture_output=True, text=True).stdout.split()
        return [int(x) for x in rows]

    def count(self):
        while not self.over.wait(0.1):
            self.most = max(self.most, len(self.workers()))

    def errors(self):
        self.log.seek(0)
        return self.log.read()[-2000:]

    def ask(self, path, body=None, on_first=None):
        """Status and text of the answer. on_first is called once as soon as some of it is there."""
        c = http.client.HTTPConnection("127.0.0.1", self.port, timeout=200)
        c.request("POST" if body else "GET", path, json.dumps(body) if body else None, {"Content-Type": "application/json"} if body else {})
        r = c.getresponse()
        text = ""
        while line := r.readline():
            text += line.decode()
            if on_first and text.count('"content"') + text.count("reasoning_content") > 3:
                on_first()
                on_first = None
        c.close()
        return r.status, text

    def answer(self, text=ASK):
        status, body = self.ask("/v1/chat/completions", dict(messages=[dict(role="user", content=text)], max_tokens=48))
        if status != 200:
            return ""
        message = json.loads(body)["choices"][0]["message"]
        return (message.get("reasoning_content") or "") + (message.get("content") or "")

    def status(self):
        return json.loads(self.ask("/v1/engine")[1])

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.over.set()
        self.proc.send_signal(signal.SIGINT)
        try:
            self.proc.wait(timeout=20)
        except subprocess.TimeoutExpired:
            self.proc.kill()
            self.proc.wait()
            check(False, "the server ends when asked to")


def silent(backend, model, draft):
    with Server(backend, model, draft) as s:
        first = s.workers()
        check(len(first) == 1 and s.status()["engine"] == "metalport" and len(s.answer()) > 60, f"our own engine answers: {first}")
        start, halted = time.monotonic(), []
        try:
            status, text = s.ask("/v1/chat/completions", dict(messages=[dict(role="user", content="Write a long story.")], max_tokens=512, stream=True),
                                 on_first=lambda: (halted.append(time.monotonic()), os.kill(first[0], signal.SIGSTOP)))
        except OSError as exc:
            text = str(exc)
        took = time.monotonic() - (halted or [start])[0]
        check("stopped answering" in text and "[DONE]" not in text, f"silent: this answer ends with an error: {text.strip().splitlines()[-1][:120]}")
        check(bool(halted) and 55 < took < 80, f"silent: after {took:.1f} s")
        now = s.status()
        check(now["hangs"] == 1 and "no sign of life" in (now["message"] or {}).get("text", ""), f"silent: {now}")
        start = time.monotonic()
        text = s.answer()
        check(len(text) > 60, f"silent: the next answer came after {time.monotonic() - start:.1f} s: {text[:80]!r}")
        now, new = s.status(), s.workers()
        check(now["engine"] == "metalport" and now["hangs"] == 1 and len(new) == 1 and new != first, f"silent: our own engine has started again: {new}, {now}")
        check(s.most == 1, f"never more than one worker at once: {s.most}")
    print("FAULTS:", faults if faults else "none")
    return bool(faults)


LENGTHS = 1100, 3900
LIMITS = {("M4 Max", "qwen4exp"): (0.64, 2.3)}      # seconds, between what was measured with the Neural Engine (0.56 and 2.06) and without it (0.70 and 2.50)


def first_word(s, tokens, seed):
    """Seconds to the first token behind a new question of about so many, and how many it had."""
    words, r = "river stone letter garden window market silver bridge winter doctor island candle mirror forest engine pocket".split(), random.Random(seed)
    text = f"List {seed}. " + " ".join(r.choice(words) for _ in range(tokens - 80)) + ". Which word came last?"
    c = http.client.HTTPConnection("127.0.0.1", s.port, timeout=100)
    start = time.monotonic()
    c.request("POST", "/v1/chat/completions", json.dumps(dict(messages=[dict(role="user", content=text)], max_tokens=4, stream=True, stream_options=dict(include_usage=True))), {"Content-Type": "application/json"})
    r, took, count = c.getresponse(), None, 0
    while line := r.readline().decode():
        if took is None and re.search(r'"(reasoning_)?content": ?"[^"]', line):
            took = time.monotonic() - start
        if found := re.search(r'"prompt_tokens": ?(\d+)', line):
            count = int(found[1])
    c.close()
    return took or 1e9, count


def long(backend, model, draft):
    from metalport.gguf import engine, modes
    chip, arch = " ".join(engine._chip()[1:]), modes.architecture(model)
    times = {}
    for way, env in (("without", dict(CORE_LONG="100000")), ("with", {})):
        with Server(backend, model, draft, env=env) as s:
            check(s.status()["engine"] == "metalport", f"{way} the Neural Engine: our own engine answers. {[x for x in s.said if 'Neural' in x]}")
            first_word(s, 300, 1)
            if way == "with":                       # its models load behind the start
                end = time.monotonic() + 62
                if arch == "qwen4exp":
                    while time.monotonic() < end and "Neural Engine: ready" not in s.errors():
                        time.sleep(0.5)
                    check("Neural Engine: ready" in s.errors(), "it says that the Neural Engine is ready")
                else:                               # Muse doesn't say it: asked until it is faster, or too long
                    seed = 50
                    while time.monotonic() < end and first_word(s, LENGTHS[0], seed)[0] > 0.9*times["without", LENGTHS[0]]:
                        seed += 1
            for n in LENGTHS:
                got = [first_word(s, n, 100*n + i) for i in range(3 if arch == "qwen4exp" else 2)]
                times[way, n] = statistics.median(t for t, _ in got)
                print(f"      {way}: {got[0][1]} tokens, first word after {', '.join(f'{t:.2f}' for t, _ in got)} s", flush=True)
            if way == "with":
                check(not s.status()["switched_off"], f"nothing is switched off: {s.status()}")
    for i, n in enumerate(LENGTHS):
        check(times["with", n] < 0.93*times["without", n], f"about {n} tokens: {times['with', n]:.2f} s with the Neural Engine, {times['without', n]:.2f} s without it")
        if most := LIMITS.get((chip, arch)):
            check(times["with", n] < most[i], f"about {n} tokens: under {most[i]} s")
    print("FAULTS:", faults if faults else "none")
    return bool(faults)


def main(backend, model, draft):
    with Server(backend, model, draft) as s:
        now, text = s.status(), s.answer()
        check(now["engine"] == "metalport" and now["reason"] is None, f"auto: our own engine, ready after {s.ready:.1f} s: {now}")
        check(len(text) > 60, f"auto: it answers: {text[:80]!r}")
        check("MetalPort's own engine answers." in " ".join(s.said), f"auto: the start message names it: {s.said}")
        first = s.workers()
        check(len(first) == 1, f"one worker: {first}")
        status, text = s.ask("/v1/chat/completions", dict(messages=[dict(role="user", content="Write a long story.")], max_tokens=512, stream=True), on_first=lambda: os.kill(first[0], signal.SIGKILL))
        check('"error"' in text and "[DONE]" not in text, f"killed: this answer ends with an error: {text.strip().splitlines()[-1][:120]}")
        start = time.monotonic()
        text = s.answer()
        check(len(text) > 60, f"killed: the next answer came after {time.monotonic() - start:.1f} s: {text[:80]!r}")
        now = s.status()
        check(now["engine"] == "llama.cpp" and "stopped while it ran" in (now["reason"] or ""), f"killed: {now}")
        check("Now llama.cpp answers" in s.errors(), "killed: the log says so")
        check(len(s.answer("What is a saw for?")) > 20, "killed: and it goes on answering")
        check(s.most == 1, f"never more than one worker at once: {s.most}")
        check(now["hangs"] == 0, "it never went silent")
    with tempfile.TemporaryDirectory(dir=Path(backend).parent) as tmp:
        broken = Path(tmp) / "backend"
        subprocess.run(["cp", "-Rc", backend, broken], check=True)
        kernel = next((broken / "own/kernels").rglob("*.metal"))
        kernel.write_text(kernel.read_text()[:-20])
        with Server(str(broken), model, draft) as s:
            now, text = s.status(), s.answer()
            check(now["engine"] == "llama.cpp" and kernel.name in (now["reason"] or ""), f"broken: ready after {s.ready:.1f} s: {now}")
            check(len(text) > 60, f"broken: it answers: {text[:80]!r}")
    with Server(backend, model, draft, "--fast-engine", "llama.cpp") as s:
        now, text = s.status(), s.answer()
        check(now["engine"] == "llama.cpp" and now["reason"] is None and len(text) > 60, f"by hand: ready after {s.ready:.1f} s: {now}")
    print("FAULTS:", faults if faults else "none")
    return bool(faults)


if __name__ == "__main__":
    from metalport.gguf import engine, modes
    why = modes.why_not_own(sys.argv[2], " ".join(engine._chip()[1:]), engine._macos())
    if why and "not released yet" in why:
        start_with = ALL_ON
    elif why:
        sys.exit("Our own engine is not for this Mac and model: " + why)
    print("The line of this Mac and model is " + ("OFF, turned on for this trial only" if why else "on, as delivered"), flush=True)
    sys.exit({(): main, ("silent",): silent, ("long",): long}[tuple(sys.argv[4:])](*sys.argv[1:4]))
