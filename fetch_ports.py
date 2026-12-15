"""Fetch only pinned data files. No remote Python or pickle checkpoints."""
import argparse
import hashlib
import json
import subprocess
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATA = ROOT / ".cache/ports"
LOCK = json.loads((ROOT/"ports.lock.json").read_text())


def digest(path, kind):
    h = hashlib.new(kind)
    if kind == "sha1":
        h.update(f"blob {path.stat().st_size}\0".encode())
    with path.open("rb") as f:
        for block in iter(lambda: f.read(4<<20),b""):
            h.update(block)
    return h.hexdigest()


def fetch(name):
    entry = LOCK[name]
    for file, info in entry["files"].items():
        target = DATA/name/file
        url = entry["url"] + info["path"]
        target.parent.mkdir(parents=True,exist_ok=True)
        def verified(p):
            return p.exists() and p.stat().st_size == info["size"] and digest(p,info["hash"]) == info["digest"]
        if not verified(target):
            tmp = target.with_suffix(target.suffix+".part")
            subprocess.run(["curl","-fsSL","--retry","3","--proto","=https",url,"-o",str(tmp)],check=True)
            if not verified(tmp):
                raise ValueError(f"Bad download for {name}/{file}")
            tmp.replace(target)
        print(name,file,flush=True)


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("names",nargs="+",choices=list(LOCK))
    for name in parser.parse_args().names:
        fetch(name)
