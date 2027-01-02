"""Puts a build of MetalPort's own engine beside the workers of an installed backend. Nothing else in it changes.

python -m validation.gguf.install_own BACKEND OWN OUT [MODELS]     OWN: what build_own.sh made. OUT: a copy of BACKEND with it. MODELS: Core ML models that only our own engine takes (Qwen4)
"""
import subprocess
import sys
from pathlib import Path

from metalport.gguf import modes


def install(backend, own, out, models=None):
    if Path(out).exists():
        raise ValueError("Use a new output directory")
    subprocess.run(["cp", "-Rc", backend, out], check=True)     # a clone: it takes no place on the disk
    return modes.add_own(own, out, models)


if __name__ == "__main__":
    print(install(*sys.argv[1:]))
