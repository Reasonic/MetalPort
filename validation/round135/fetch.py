"""Download and hash the two upstream projects without executing them."""

import json
from pathlib import Path
import shutil
from validation.round134.fetch import fetch


def main():
    root = Path(".cache/round135")
    manifest = Path(__file__).with_name("inputs.json")
    for name, entry in json.loads(manifest.read_text()).items():
        fetch(root / name, entry["url"], entry["sha256"])
    shutil.copyfile(Path(__file__).with_name("segment.py"), root / "app/segment.py")


if __name__ == "__main__":
    main()
