"""Download pinned graph and attention fixtures or check an existing local set."""

import argparse
import hashlib
import json
from pathlib import Path

LOCK = Path(__file__).with_name("transfer-lock.json")
FILES = (
    "config.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "model.safetensors",
    "preprocessor_config.json",
    "vocab.txt",
)


def main():
    models = json.loads(LOCK.read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("keys", choices=sorted(models), nargs="+")
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    for key in args.keys:
        item = models[key]
        folder = args.directory / key
        if not args.check_only:
            from huggingface_hub import snapshot_download

            snapshot_download(
                item["model"],
                revision=item["revision"],
                allow_patterns=list(FILES),
                local_dir=folder,
            )
        with (folder / "model.safetensors").open("rb") as src:
            digest = hashlib.file_digest(src, "sha256").hexdigest()
        if digest != item["weights_sha256"]:
            raise ValueError(f"Unexpected weight digest for {key}")
        print(key, item["model"], digest, flush=True)


if __name__ == "__main__":
    main()
