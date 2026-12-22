"""Audit the M5 branch panel, unittest logs and M5/RTX queue fingerprints offline."""

import hashlib
import json
import math
import struct
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA = HERE.parents[1] / "evidence/field/u117"
LOCK = json.loads((HERE / "visible-lock.json").read_bytes())


def branches(version, transformers):
    report = json.loads((DATA / f"branches-{version}.json").read_bytes())
    assert report["torch"] == version and report["transformers"] == transformers
    assert report["seed"] == 117 and report["implicit_fallback"] is False
    cases = {
        "distil": (34, 768, 768),
        "tiny": (34, 384, 1536),
        "fr": (34, 768, 3072),
        "bart": (34, 768, 3072),
        "regs": (522, 768, 768),
    }
    assert [r["name"] for r in report["rows"]] == list(cases)
    errors = []
    for row in report["rows"]:
        name = row["name"]
        n, k, d = cases[name]
        assert row["checkpoint"] == LOCK[name]
        assert row["input_shape"] == [n, k] and row["output_shape"] == [n, d]
        assert row["route"] == ("separate" if name == "distil" else "torch.cond")
        assert row["route_max_abs"] == [0.0] * 16
        assert len(row["max_abs"]) == 16
        errors.extend(row["max_abs"])
    assert all(math.isfinite(e) and 0 <= e <= 1e-5 for e in errors)
    assert max(errors) == (0 if version == "2.9.1" else 2.6226043701171875e-6)
    print(
        f"{version} | {len(errors)} routed matches | {errors.count(0)} exact eager matches | max {max(errors):.8g}"
    )
    return report["torch_revision"]


def events(revision):
    result = json.loads((DATA / "ordered.json").read_bytes())
    assert result["schema"] == "ordered-reset-v1" and result["stable_bindings"] is True
    assert result["device"] == "mps" and result["hardware"] == "Apple M5"
    assert result["torch"] == "2.14.0" and result["torch_revision"] == revision
    assert result["queues"] == 3 and result["reset_after"] == [24, 48]
    assert result["completed_events"] == 48
    expected = []
    src = list(range(32))
    other = [-v for v in src]
    for bias in (2, -3):
        for i in range(24):
            src = [v + 1 for v in src]
            other = [v - 2 for v in other]
            state = [v + bias for v in (src if i % 2 else other)]
            dst = [-99] * 32
            dst[2:24] = state[3:25]
            state[16:] = [0] * 16
            expected.append(
                hashlib.sha256(struct.pack("<64f", *state, *dst)).hexdigest()
            )
    assert expected == result["replay_sha256"]
    cuda = json.loads((DATA / "ordered-rtx4070.json").read_bytes())
    assert cuda["device"] == "cuda"
    assert cuda["hardware"] == "NVIDIA GeForce RTX 4070 Laptop GPU"
    assert cuda["torch"] == "2.9.1+cu128"
    for key in (
        "schema",
        "stable_bindings",
        "queues",
        "completed_events",
        "reset_after",
        "replay_sha256",
    ):
        assert result[key] == cuda[key], key
    print("M5 and RTX 4070 Laptop GPU matched all 48 snapshots across two captures")


def tests(version, skipped):
    lines = (DATA / f"suite-{version}.txt").read_text().splitlines()
    cases = [line.split(" ... ") for line in lines if line.startswith("test_")]
    assert (
        len(cases) == 86 and sum(r.startswith("skipped ") for _, r in cases) == skipped
    )
    assert sum(r == "ok" for _, r in cases) == 86 - skipped
    assert lines[-1] == ("OK" if not skipped else f"OK (skipped={skipped})")
    names = {test for test, _ in cases}
    assert (
        len(names) == 86
        and sum("(test_graph_lifetime." in test for test in names) == 11
    )
    return names


if __name__ == "__main__":
    if not __debug__:
        raise SystemExit("Run with assertions enabled")
    assert tests("2.14.0", 0) == tests("2.9.1", 10)
    branches("2.9.1", "4.57.3")
    events(branches("2.14.0", "5.25.1"))
