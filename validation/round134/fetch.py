"""Download the fixed test inputs. Does not import or execute any upstream code."""

from hashlib import sha256
import json
from pathlib import Path
import subprocess
from tempfile import NamedTemporaryFile


def verify(path, digest):
    with path.open("rb") as f:
        h = sha256()
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
        if h.hexdigest() != digest:
            raise ValueError(f"Unexpected SHA-256 for {path.name}")


def fetch(path, url, digest):
    if path.exists():
        verify(path, digest)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=path.parent, delete=False) as f:
        tmp = Path(f.name)
    try:
        subprocess.run(
            [
                "curl",
                "--proto",
                "=https",
                "--retry",
                "2",
                "--max-filesize",
                "1300000000",
                "-fsSL",
                url,
                "-o",
                str(tmp),
            ],
            check=True,
        )
        verify(tmp, digest)
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def main():
    root = Path(".cache/round134")
    for name, m in json.loads(
        Path(__file__).with_name("models.json").read_text()
    ).items():
        for file, digest in m["files"].items():
            fetch(
                root / name / file,
                f"https://huggingface.co/{m['id']}/resolve/{m['revision']}/{file}",
                digest,
            )
    for name, m in json.loads(
        Path(__file__).with_name("modules.json").read_text()
    ).items():
        fetch(root / (name + ".py"), m["url"], m["sha256"])


if __name__ == "__main__":
    main()
