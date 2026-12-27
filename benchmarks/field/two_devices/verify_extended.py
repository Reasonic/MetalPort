"""Validate a gathered M2/4070 run directory with NumPy only."""
import hashlib
import json
from pathlib import Path
import sys

import numpy as np

from packed import PTX, fixture, reference, variants
from verify import profile, ranks


def digest(data):
    return hashlib.sha256(data).hexdigest()


def check_packed(rows, binary):
    it = iter(rows)
    for op, a, b, route, code in variants():
        if binary and route != "ptx":
            continue
        if route == "ptx":
            code = PTX.replace("OPCODE", code)
        for seed in (184, 125121, 631112):
            row = next(it)
            data = fixture(seed)
            out = np.pad(reference(data, op, a, b), 1, constant_values=91)
            assert (row["op"], row["signed"], row["seed"]) == (op, a + b, seed)
            assert row["route"] == ("cubin" if binary else route)
            assert row["inputs"] == digest(data.tobytes())
            assert row["output"] == digest(out.tobytes())
            if not binary:
                assert row["code"] == digest(code.encode())
    assert not list(it)


def check(folder, version):
    def read(name):
        return json.loads((folder / (name + ".json")).read_bytes())

    for name, count in (("packed", 84), ("packed-sm89", 42)):
        rows = read(f"{name}-{version}")
        assert len(rows) == count and rows == read(f"{name}-cuda")
        check_packed(rows, name == "packed-sm89")
    cache = read("cache-" + version)
    oracle = read("profile-cuda")
    assert cache["device"] == "mps" and cache["torch"] == version
    for key in ("static", "dynamic", "plugin"):
        assert cache[key] == oracle[key]
    profile(cache)
    pair = read("mixed-" + version)
    assert pair["controller"] == "mps" and pair["responder"] == "cuda"
    assert pair["torch"] == version
    ranks(pair, mixed=True)
    shapes = [(m, n, d, causal) for m, n in ((1, 1), (13, 23), (16, 64), (17, 63), (65, 9))
              for d in (16, 32, 64) for causal in (False, True)]
    mac = read("retained-mps-" + version)
    gpu = read("retained-cuda-2.9.1+cu128")
    for i, (a, b, shape) in enumerate(zip(mac, gpu, shapes, strict=True)):
        assert tuple(a["shape"]) == shape == tuple(b["shape"])
        m, n, d, _ = shape
        rng = np.random.default_rng(37291 + 811 + i)
        raw = b"".join(rng.uniform(-0.5, 0.5, (1, s, d)).astype("<f4").tobytes()
                       for s in (m, n, n))
        assert a["inputs"] == b["inputs"] == digest(raw)
        assert all(0 <= err <= 2e-5 for err in (a["cpu"], b["cpu"], a["cuda"]))
    print(version, "126 packed cases, 57 source replays, 134 exchanges, 7 rejections, 30 attention cases")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable checks")
    check(Path(sys.argv[1]), sys.argv[2])
