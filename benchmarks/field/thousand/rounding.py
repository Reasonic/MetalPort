"""Explain the two large signed errors offline, preserving the FP64 criterion."""

import gzip
import json
from pathlib import Path

import numpy as np
from program import digest, inputs

ROOT = Path(__file__).resolve().parents[3]


def fused(x, multiplier, addend):
    # For these bounded inputs the binary64 product and sum retain the
    # significant bits that affect the final rounding to FP32.
    return (x.astype(np.float64) * multiplier + addend).astype(np.float32)


def reproduce(i, data):
    a, b = data["in_ptr0"], data["in_ptr1"]
    if i == 281:
        w = 1 - a
        gpu = fused(-w, 600, fused(w, 600, b))
        return gpu, b, (gpu, a)
    assert i == 526
    weights = a.reshape(-1, 4).T
    values = np.clip(b.reshape(-1, 4).T, -1, 1)
    wide = weights.astype(np.float64)
    control = sum(wide / sum(wide) * values).astype(np.float32)
    # Replay the FP32 denominator and the PTX accumulation order. Division
    # is modeled by reciprocal-multiply here, without a GPU-specific estimate.
    t = weights * (1 / sum(weights))
    y = t[1] * values[1]
    for k in (0, 2, 3):
        y = fused(t[k], values[k], y)
    return y, control, (y,)


def main():
    records = json.loads(
        gzip.decompress((ROOT / "evidence/field/thousand/signed.json.gz").read_bytes())
    )
    panel = json.loads((Path(__file__).parent / "lock.json").read_bytes())
    for i in (281, 526):
        data = inputs(panel[i]["sizes"], 912304 + i, None)
        before = digest(
            b"".join(
                np.pad(t, 128, constant_values=-3141.25).tobytes()
                for t in data.values()
            )
        )
        gpu, ref, outputs = reproduce(i, data)
        err = abs(gpu.astype(float) - ref)
        ratio = err / (3e-5 + 3e-5 * abs(ref.astype(float)))
        worst = int(ratio.argmax())
        fingerprint = digest(b"".join(t.tobytes() for t in outputs))
        same = 0
        for rows in records.values():
            clips = [r for r in rows if r["i"] == i]
            assert {r["layout"] for r in clips} == {
                "ptx",
                "cubin",
                "source",
                "extension",
            } and len(clips) == 4
            for row in clips:
                assert row["inputs"] == before and row["signed"]
                assert row["cpu_ratio"] == ratio[worst] > 1 and row["cpu"] == err.max()
                same += int(row["output"] == fingerprint)
        if i == 281:
            assert same == 12
        print(
            i,
            "index",
            worst,
            "FP32",
            float(gpu[worst]),
            "FP64 rounded to FP32",
            float(ref[worst]),
            "ratio",
            float(ratio[worst]),
            "identical full arrays",
            same,
            "of 12",
        )


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable checks")
    main()
