"""Check pinned source files and extract only the required Python dependencies."""

import json
from pathlib import Path
import tarfile
from validation.round134.fetch import fetch, verify

ROOT = Path(".cache/round174").resolve()


def inputs(download=False):
    files = json.loads(Path(__file__).with_name("inputs.json").read_text())
    for name, entry in files["sources"].items():
        target = ROOT / name
        if download:
            fetch(target, entry["url"], entry["sha256"])
        else:
            verify(target, entry["sha256"])
    for package, entry in files["legacy"].items():
        archive = ROOT / entry["url"].split("/")[-1]
        if download:
            fetch(archive, entry["url"], entry["sha256"])
        else:
            verify(archive, entry["sha256"])
        with tarfile.open(archive) as stream:
            for item in stream:
                if not item.isfile() or not item.name.endswith(".py"):
                    continue
                parts = Path(item.name).parts[1:]
                if not parts or parts[0] != package or ".." in parts:
                    continue
                if package == "mmcls" and "/".join(parts[1:]) not in (
                    "models/builder.py",
                    "models/backbones/base_backbone.py",
                ):
                    continue
                dest = ROOT.joinpath(
                    "legacy" if package == "mmcv" else "rednet", *parts
                )
                if dest.resolve() != dest:
                    raise ValueError("Linked dependency")
                data = stream.extractfile(item).read()
                if download and not dest.exists():
                    dest.parent.mkdir(exist_ok=True, parents=True)
                    dest.write_bytes(data)
                if dest.read_bytes() != data:
                    raise ValueError(f"Unexpected dependency {dest}")


if __name__ == "__main__":
    inputs(True)
