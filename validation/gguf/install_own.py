"""Puts the worker on our own engine into a copy of an installed backend, so that the server starts it in fast mode.

python -m validation.gguf.install_own BACKEND OWN OUT     OWN: what build_own.sh made. The server loads OUT as it loads BACKEND
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

from metalport.gguf import backend as gguf
from metalport.gguf import modes
from metalport.gguf.engine import LIBS, WORKER


def install(backend, own, out):
    backend, own, out = map(Path, (backend, own, out))
    if out.exists():
        raise ValueError("Use a new output directory")
    label = modes.label(backend / modes.FAST)
    if label is None:
        raise ValueError("This backend has no fast mode")
    subprocess.run(["cp", "-Rc", backend, out], check=True)     # a clone: it takes no place on the disk
    fast = out / modes.FAST
    shutil.copy2(own / WORKER, fast / WORKER)
    shutil.rmtree(fast / "kernels", ignore_errors=True)         # of an older worker of ours
    shutil.copytree(own / "kernels", fast / "kernels")
    for name in ("chats-mb.txt", "long-prompts.txt"):          # settings beside the program, one number each
        (fast / name).unlink(missing_ok=True)
        if (own / name).exists():
            shutil.copy2(own / name, fast / name)
    (fast / (WORKER + ".json")).write_text(json.dumps({n: gguf.sha(fast / n) for n in (*LIBS, WORKER)}, sort_keys=True))
    label.update(architectures=["muse-glimmer", "qwen4exp"], sha256={n: gguf.sha(fast / n) for n in modes.BOUND})
    (fast / modes.LABEL).write_text(json.dumps(label, indent=2, sort_keys=True) + "\n")
    modes.label(fast)


if __name__ == "__main__":
    install(*sys.argv[1:])
