"""Mac-only field tests with pinned upstream inputs."""

import hashlib
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
LOCK = json.loads((HERE / "lock.json").read_bytes())
ROOT = Path(".cache/macgap").resolve()


def source(name, fetch=False):
    spec = LOCK[name]
    path = ROOT / name
    if fetch and not path.exists():
        from urllib.request import urlopen

        ROOT.mkdir(parents=True, exist_ok=True)
        url = "https://raw.githubusercontent.com/{repo}/{commit}/{path}".format(**spec)
        with urlopen(url, timeout=40) as response:
            data = response.read(1 << 20)
        if hashlib.sha256(data).hexdigest() != spec["sha256"]:
            raise ValueError(name)
        path.write_bytes(data)
    data = path.read_bytes()
    if hashlib.sha256(data).hexdigest() != spec["sha256"]:
        raise ValueError(name)
    return data.decode()


def save(path, **data):
    import os

    import torch

    if (
        not __debug__
        or not torch.backends.mps.is_available()
        or os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "0"
    ):
        raise RuntimeError("Use MPS with assertions and no implicit fallback")
    Path(path).write_text(
        json.dumps(
            dict(torch=torch.__version__, implicit_fallback=False, **data),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
