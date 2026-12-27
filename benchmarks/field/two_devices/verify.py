"""Verify the two-device records without importing a GPU runtime."""

import base64
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import re
import numpy as np

DATA = Path(__file__).resolve().parents[3] / "evidence/field/two_devices"


def read(group, v):
    doc = json.loads((DATA / f"{group}-{v}.json").read_bytes())
    assert doc["torch"] == ("2.9.1+cu128" if v == "cuda" else v)
    if group in ("pair", "loopback"):
        assert doc["controller"] == "mps"
        assert doc["responder"] == ("cuda" if group == "pair" else "mps")
    else:
        assert doc["device"] == ("cuda" if v == "cuda" else "mps")
    return doc


def array(item, expected):
    assert item["shape"] == list(expected.shape) and item["dtype"] == "<f4"
    assert (
        base64.b64decode(item["bytes"], validate=True)
        == expected.astype("<f4").tobytes()
    )


def profile(doc):
    for kind in ("static", "dynamic", "plugin"):
        iterator = iter(doc[kind])
        for n in [4] if kind == "static" else range(1, 10):
            for shift in (-21, 0, 19):
                row = next(iterator)
                assert row["n"] == n
                x = ((np.arange(n * 3).reshape(n, 3) * 7 + shift) % 31 - 15) / 8
                y = np.maximum(x @ np.array([[1, -2], [3, 0.5], [-1, 1]]), 0)
                array(row["source"], x)
                array(row["output"], (y + 1) ** 2 if kind == "plugin" else y)
        assert list(iterator) == []


def ranks(doc, mixed=False):
    expected = dict(
        wrong_op="ValueError",
        wrong_root="ValueError",
        wrong_shape="ValueError",
        stall="TimeoutError",
        disconnect="EOFError",
        dropped_ack="EOFError",
        wrong_digest="ValueError",
    )
    expected["mixed" if mixed else "healthy"] = None
    assert doc["host_staged"] is True
    for r, (name, status) in zip(doc["rows"], expected.items(), strict=True):
        assert (r["mode"], r["rejection"]) == (name, status)
        assert (r["completed"], r["maximum"]) == ((2, 2) if status else (120 if mixed else 40, 12000))
        assert r["wire_bytes"] > 0


def compare(group, v):
    report = read(group, v)
    control = read(group, "cuda")
    rows = report["rows"]
    tile = group == "tiles"
    if tile:
        assert Counter(r["case"][0] for r in rows) == dict(
            flash=8, state=16, edge=36, stream=24
        )
        assert len({tuple(r["case"]) for r in rows}) == 84
    else:
        assert Counter(r["case"] for r in rows) == {5: 8, 104: 18}
        assert report["edited"] == control["edited"] and set(control["edited"]) == {
            "5",
            "104",
        }
        assert len({r["inputs"] for r in rows}) == 26
    for i, (a, b) in enumerate(zip(rows, control["rows"], strict=True)):
        assert a["case"] == b["case"] and a["inputs"] == b["inputs"]
        assert re.fullmatch("[a-f0-9]{64}", a["inputs"])
        if tile:
            kind, m, n, d, _, _ = a["case"]
            rng = np.random.default_rng(37291 + i)
            h = 1 if kind in ("edge", "stream") else 2
            dtype = np.float16 if kind == "flash" else np.float32
            data = b"".join(
                rng.uniform(-0.5, 0.5, (h, s, d)).astype(dtype).tobytes()
                for s in (m, n, n)
            )
            assert hashlib.sha256(data).hexdigest() == a["inputs"]
        limit = (
            dict(flash=0.002, state=1e-4, edge=2e-5, stream=2e-5)[kind]
            if tile
            else 3e-5
        )
        assert b["cuda"] == 0
        for err in [a["cuda"], a["cpu"], b["cpu"]]:
            assert math.isfinite(err) and 0 <= err <= limit
    print(v, group, len(rows), "max |MPS - CUDA|", max(r["cuda"] for r in rows))


def main():
    profile(read("profile", "cuda"))
    for v in ("2.9.1", "2.14.0"):
        compare("tiles", v)
        compare("repairs", v)
        profile(read("profile", v))
        ranks(read("pair", v))
        ranks(read("loopback", v))
        print(v, "57 exact replays, 54 rank calls and 7 failures per transport run")


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable checks")
    main()
