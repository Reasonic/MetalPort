"""Optional local cache for the FP16 UMT5 inputs used by Wan inference."""

import hashlib
import json
import os
from pathlib import Path
import tempfile

import numpy as np

SHAPE = (1, 512, 4096)
SIZE = 2 * int(np.prod(SHAPE))


def cache_key(data, prompt, versions):
    # Do not reread the 11 GB text encoder on every hit. Model files are
    # immutable within the trusted local checkout, replacements invalidate it.
    assets = {}
    for folder in ("text_encoder", "tokenizer"):
        for file in sorted((data / folder).iterdir()):
            if file.is_file():
                stat = file.stat()
                assets[str(file.relative_to(data))] = (
                    stat.st_size,
                    stat.st_mtime_ns,
                    stat.st_ctime_ns,
                    stat.st_ino,
                )
    source = Path(__file__).with_name("wan_video.py").read_bytes()
    key = json.dumps(["wan-fp16-v1", prompt, versions, assets], sort_keys=True).encode()
    return hashlib.sha256(source + key).hexdigest()


def cached_context(folder, key, compute):
    """Fixed-size bytes only. Reject partial, misplaced or corrupted entries."""
    folder.mkdir(mode=0o700, parents=True, exist_ok=True)
    path = folder / (key + ".bin")
    prefix = bytes.fromhex(key)
    try:
        with path.open("rb") as f:
            digest = f.read(32)
            blob = f.read(SIZE + 1)
        if len(blob) == SIZE and hashlib.sha256(prefix + blob).digest() == digest:
            return np.frombuffer(blob, dtype="<f2").reshape(SHAPE).copy(), True
    except FileNotFoundError:
        pass
    value = compute()
    if value.shape != SHAPE or value.dtype != np.float16 or not np.isfinite(value).all():
        raise ValueError("Invalid UMT5 encoding")
    blob = value.astype("<f2", copy=False).tobytes()
    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as f:
        temp = Path(f.name)
        try:
            f.write(hashlib.sha256(prefix + blob).digest())
            f.write(blob)
            f.close()
            os.replace(temp, path)
        finally:
            temp.unlink(missing_ok=True)
    return value, False


def encode_cached(prompt):
    import platform
    import torch
    import transformers
    import tokenizers
    from wan_video import DATA, encode

    versions = [
        torch.__version__,
        transformers.__version__,
        tokenizers.__version__,
        platform.mac_ver()[0],
        torch.backends.mps.get_name(),
    ]
    key = cache_key(DATA, prompt, versions)
    value, hit = cached_context(
        DATA.parent / "ports/prompt-cache",
        key,
        lambda: encode([prompt]).half().detach().cpu().numpy(),
    )
    return torch.from_numpy(value).to("mps"), hit
