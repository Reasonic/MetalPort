"""Where our own engine can't work, llama.cpp's has to answer, through the real server: python -m validation.gguf.t_switch_refused BACKEND BUILT MODEL DRAFT CASE...

BACKEND: an installed one without our own engine. BUILT: a folder of build_own.sh. Needs the graphics chip, 15 to 25 s for each case. Each time the reason has to be in the status.
  memory     the engine is told that the graphics chip can use 12 GB only
  kernels    a kernel file that doesn't compile, with a correct label: so the engine finds it, not the hashes
  make       a kernel that compiles, but can't be made for this chip: that shows when the model is loaded
  chip       the server believes that this is an M1. Then our own engine must not even be started
  macos      the same with macOS 15
  file       a model file that is cut off: no engine can read it, so the server has to end with a message, not to hang or crash
"""
import os
import signal
import subprocess
import sys
import tempfile
import time
from pathlib import Path

from metalport.gguf import modes
from validation.gguf import t_engine_switch as t

# Python reads this file by itself at its start
PRETEND = '''
import os
if os.environ.get("PRETEND"):
    from metalport.gguf import engine
    chip, macos = os.environ["PRETEND"].split(";")
    engine._chip, engine._macos = (lambda: ["Apple", *chip.split()]), (lambda: int(macos))
'''


STEP, ALL = 30, 235             # seconds for a start, an answer or an end, and for everything
began = time.monotonic()


def too_long(*_):
    raise TimeoutError


def falls_back(name, backend, model, draft, wanted, started=None, **env):
    def limit():
        left = began + ALL - time.monotonic()
        if left < 1:
            raise TimeoutError
        signal.alarm(int(min(STEP, left)))
    os.environ.update(env)
    try:
        limit()
        with t.Server(str(backend), model, draft) as s:
            limit()
            now, text = s.status(), s.answer()
            limit()
            t.check(now["engine"] == "llama.cpp" and wanted in (now["reason"] or ""), f"{name}: ready after {s.ready:.1f} s: {now}")
            t.check(len(text) > 60, f"{name}: llama.cpp answers in {now['mode']} mode: {text[:70]!r}")
            t.check(len(s.workers()) == 1, f"{name}: one worker is left")
            line = next((x for x in s.said if "llama.cpp's engine answers, not MetalPort's own: " in x), "")
            t.check(wanted in line, f"{name}: the server's log says so: {line!r}")
    except TimeoutError:
        t.check(False, f"{name}: every step within {STEP} s, all within {ALL} s")
        subprocess.run(["pkill", "-P", str(os.getpid())])          # the server. Its worker ends with it
    finally:
        signal.alarm(0)
        for k in env:
            del os.environ[k]


def main(backend, built, model, draft, *cases):
    signal.signal(signal.SIGALRM, too_long)
    t.start_with = t.ALL_ON         # also where a line of modes.OWN_LINES is still off: else nobody would ask our own engine at all
    with tempfile.TemporaryDirectory(dir=Path(backend).resolve().parent) as tmp:
        tmp = Path(tmp)
        (tmp/"sitecustomize.py").write_text(PRETEND)

        def install(name, change=None):
            subprocess.run(["cp", "-Rc", built, tmp/(name + "-own")], check=True)
            if change:
                change(tmp/(name + "-own")/"kernels")
            subprocess.run(["cp", "-Rc", backend, tmp/name], check=True)
            modes.add_own(tmp/(name + "-own"), tmp/name)
            return tmp/name

        def hungry(kernels):
            f = kernels/"round.metal"
            text = f.read_text()
            assert text.count("    threadgroup uint go;\n") == 1
            f.write_text(text.replace("    threadgroup uint go;\n", "    threadgroup uint go; threadgroup uint much[100000]; much[i] = place; real[0].x = much[place];\n"))
        whole = install("whole")
        if "memory" in cases:
            falls_back("memory", whole, model, draft, "can use 12.0 GB", CORE_MEMORY="12,100")
        if "kernels" in cases:
            falls_back("kernels", install("broken", lambda k: (k/"muse_plain.metal").write_text("kernel void broken( {")), model, draft, "muse_plain.metal")
        if "make" in cases:
            falls_back("make", install("hungry", hungry), model, draft, "piece_gate")
        path = f"{tmp}:{os.environ.get('PYTHONPATH', os.getcwd())}"
        if "chip" in cases:
            falls_back("chip", whole, model, draft, "not tested", PRETEND="M1;26", PYTHONPATH=path)
        if "macos" in cases:
            chip = subprocess.run(["sysctl", "-n", "machdep.cpu.brand_string"], capture_output=True, text=True).stdout.split(maxsplit=1)[1].strip()
            falls_back("macos", whole, model, draft, "before macOS 26", PRETEND=f"{chip};15", PYTHONPATH=path)
        if "file" in cases:
            cut = tmp/"cut.gguf"
            with open(model, "rb") as f, open(cut, "wb") as to:
                to.write(f.read(60 << 20))
                to.truncate(os.path.getsize(model)//2)
            began = time.monotonic()
            p = subprocess.run([sys.executable, *t.start_with, "gguf", "serve", "--backend", str(whole), "--model", str(cut), "--plugin", "dflash2", "--predictor", "draft", "--draft-model", draft,
                                "--mode", "fast", "--port", "0"], capture_output=True, text=True, timeout=STEP)
            said = p.stderr.strip().splitlines()[-4:]
            t.check(p.returncode not in (0, None) and p.returncode > 0 and time.monotonic() - began < 30 and any(x in p.stderr for x in ("incomplete", "damaged", "corrupted", "file bounds", "failed to load")), f"file: ended with {p.returncode} after {time.monotonic() - began:.1f} s: {said}")
    print("FAULTS:", t.faults if t.faults else "none")
    return bool(t.faults)


if __name__ == "__main__":
    sys.exit(main(*sys.argv[1:]))
