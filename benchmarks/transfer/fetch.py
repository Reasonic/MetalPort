"""Download only the pinned inputs. Never execute project code here."""

import hashlib
import json
from pathlib import Path
import subprocess
import tempfile

HERE = Path(__file__).resolve().parent
CACHE = HERE.parents[1] / ".cache/transfer1/project"


def checksum(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def main():
    for lock in ("lock.json", "extra.json"):
        for rel, item in json.loads((HERE / lock).read_bytes())["files"].items():
            dest = CACHE / rel
            if not dest.resolve().is_relative_to(CACHE.resolve()):
                raise ValueError(rel)
            if not dest.exists():
                dest.parent.mkdir(parents=True, exist_ok=True)
                with tempfile.NamedTemporaryFile(dir=dest.parent) as f:
                    subprocess.run(
                        [
                            "curl",
                            "-q",
                            "-fsSL",
                            "--proto",
                            "=https",
                            "--retry",
                            "2",
                            item["url"],
                            "-o",
                            f.name,
                        ],
                        check=True,
                    )
                    if checksum(Path(f.name)) != item["sha256"]:
                        raise ValueError("Unexpected download " + rel)
                    dest.hardlink_to(f.name)
            if checksum(dest) != item["sha256"]:
                raise ValueError("Local file differs from pin " + rel)
            print("verified", rel)


if __name__ == "__main__":
    main()
