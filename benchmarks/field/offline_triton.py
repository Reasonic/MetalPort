"""Run MetalPort's pinned Triton worker on Linux without a GPU or network."""

import hashlib
import subprocess
import sys
from pathlib import Path

from benchmarks.compatibility.export import CACHE, IMAGE, SHA


def command():
    (wheel,) = CACHE.glob("triton-3.5.1-*.whl")
    if hashlib.sha256(wheel.read_bytes()).hexdigest() != SHA:
        raise ValueError("Unexpected compiler wheel")
    worker = Path("metalport/compiler/triton_export.py")
    return [
        "docker",
        "run",
        "--rm",
        "-i",
        "--network=none",
        "--platform=linux/amd64",
        "--pull=never",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges",
        "--memory=4g",
        "--pids-limit=128",
        "-v",
        f"{wheel.resolve()}:/tmp/{wheel.name}:ro",
        "-v",
        f"{worker.resolve()}:/tmp/worker.py:ro",
        IMAGE,
        "sh",
        "-ec",
        "cd /tmp && python -m pip install --quiet --disable-pip-version-check --no-cache-dir --no-index --no-deps *.whl >&2 && python worker.py",
    ]


if __name__ == "__main__":
    sys.exit(subprocess.call(command()))
