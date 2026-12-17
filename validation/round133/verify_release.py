"""Compare committed runtime files, an installed wheel and benchmark metadata."""

import hashlib
import json
from pathlib import Path
import subprocess
import sys


def git(*args):
    return subprocess.check_output(["git", *args])


def verify(commit, install, report):
    root = Path(install) / "metalport"
    tags = (".py", ".metal", ".cu")
    tree = git("ls-tree", "-r", "-z", commit, "--", "metalport").decode()
    blobs = {}
    for entry in tree.split("\0"):
        if not entry:
            continue
        info, name = entry.split("\t", 1)
        if name.endswith(tags):
            blobs[name.removeprefix("metalport/")] = info.split()[2]
    wheel = {
        p.relative_to(root).as_posix(): p for p in root.rglob("*") if p.suffix in tags
    }
    if not blobs or wheel.keys() != blobs.keys():
        raise ValueError(f"Runtime file set mismatch {blobs.keys() ^ wheel.keys()}")
    h = hashlib.sha256()
    for name in sorted(blobs, key=Path):
        data = wheel[name].read_bytes()
        if (
            git("hash-object", "--no-filters", str(wheel[name])).decode().strip()
            != blobs[name]
        ):
            raise ValueError(f"Git and wheel differ at {name}")
        h.update(name.encode())
        h.update(hashlib.sha256(data).digest())
    if (
        h.hexdigest()
        != json.loads(Path(report).read_text())["software"]["runtime_sha256"]
    ):
        raise ValueError("Benchmark used a different runtime")
    print(f"{len(blobs)} matching runtime files, SHA-256 {h.hexdigest()}")


if __name__ == "__main__":
    verify(*sys.argv[1:])
