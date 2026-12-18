"""Download the pinned MLX-Serve H3 pack on request and verify inference files."""
import argparse
import hashlib
import json
from pathlib import Path


def verify(folder, manifest):
    for name, expected in manifest["sha256"].items():
        with (folder / name).open("rb") as f:
            digest = hashlib.file_digest(f, "sha256").hexdigest()
        if digest != expected:
            raise ValueError(f"Checksum mismatch for {name} in {folder}")
        print(f"OK {name}", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=Path(".cache/h3/serve"))
    parser.add_argument("--download", action="store_true", help="Fetch about 41 GB from Hugging Face")
    args = parser.parse_args()
    pack = json.loads(Path(__file__).with_name("pack.json").read_text())
    if args.download:
        from huggingface_hub import snapshot_download
        snapshot_download(pack["repo"], revision=pack["revision"], local_dir=args.model, max_workers=2)
    verify(args.model, pack)
