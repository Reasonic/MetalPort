"""Check pinned source files and extract only the required Python dependencies."""

import json
from pathlib import Path
import zipfile
from validation.round134.fetch import fetch, verify

ROOT = Path(".cache/round204").resolve()


def inputs(download=False):
    files = json.loads(Path(__file__).with_name("inputs.json").read_text())
    for name, entry in files["sources"].items():
        target = ROOT / name
        if download:
            fetch(target, entry["url"], entry["sha256"])
        else:
            verify(target, entry["sha256"])
    entry = files["spikingjelly"]
    archive = ROOT / entry["url"].split("/")[-1]
    if download:
        fetch(archive, entry["url"], entry["sha256"])
    else:
        verify(archive, entry["sha256"])
    with zipfile.ZipFile(archive) as stream:
        for name in stream.namelist():
            if not name.startswith("spikingjelly/") or not name.endswith(".py"):
                continue
            target = ROOT / name
            if ".." in target.parts or target.resolve() != target:
                raise ValueError(name)
            data = stream.read(name)
            if download and not target.exists():
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(data)
            if target.read_bytes() != data:
                raise ValueError(name)


if __name__ == "__main__":
    inputs(True)
