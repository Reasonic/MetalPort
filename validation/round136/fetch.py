"""Download or verify all pinned sources and weights. Never run setup.py."""

import json
from pathlib import Path

from validation.round134.fetch import fetch, verify

ROOT = Path(".cache/round136").resolve()


def inputs(download=False):
    for name, entry in json.loads(
        Path(__file__).with_name("inputs.json").read_text()
    ).items():
        file = ROOT / name
        if download:
            fetch(file, entry["url"], entry["sha256"])
        else:
            verify(file, entry["sha256"])


if __name__ == "__main__":
    inputs(download=True)
