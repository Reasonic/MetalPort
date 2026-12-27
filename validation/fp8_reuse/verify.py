"""Fail closed if a pair differs in inputs, model, output digest or workload."""

import argparse
import hashlib
import json
from pathlib import Path
from statistics import median

import numpy as np


def check(ok, message):
    if not ok:
        raise ValueError(message)


def read(prefix):
    data = json.loads(Path(str(prefix) + ".json").read_text())
    with np.load(str(prefix) + ".npz", allow_pickle=False) as arrays:
        results = dict(arrays)
    keys = set()
    for row in data["rows"]:
        key = f"{row['kind']}_{row['tokens']}"
        check(key not in keys, "Duplicate workload")
        keys.add(key)
        y = results[key]
        check(y.dtype == np.float32 and np.isfinite(y).all(), "Invalid output")
        check(hashlib.sha256(y.tobytes()).hexdigest() == row["output"], "Output digest")
    sizes = (64, 128, 512, 2048) if data.get("long") else (1, 2, 3, 4, 5, 7, 8, 16, 32)
    expected = {f"{k}_{n}" for k in ("dense", "expert") for n in sizes}
    check(keys == expected == set(results), "Missing workload")
    return data, results


def verify(mac, cuda):
    a, outputs = read(mac)
    b, refs = read(cuda)
    check(a["device"] == "mps" and b["device"] == "cuda", "Incorrect device")
    for k in ("model", "revision", "layer", "expert", "fixture"):
        check(a[k] == b[k], f"Different {k}")
    a["cuda_torch"] = b["torch"]
    for row, other in zip(a["rows"], b["rows"], strict=True):
        for k in ("kind", "tokens", "x"):
            check(row[k] == other[k], f"Different {k}")
        key = f"{row['kind']}_{row['tokens']}"
        y, ref = outputs[key].astype(np.float64), refs[key].astype(np.float64)
        check(y.shape == ref.shape and np.linalg.norm(ref) > 0, "Invalid reference")
        rel = float(np.linalg.norm(y - ref) / np.linalg.norm(ref))
        check(rel < 1e-5, "CUDA relative L2 error")
        row["cuda_relative_l2"] = rel
        row["cuda_output"] = other["output"]
        ctrl, test = (row["times_ms"][k] for k in ("control", "reuse"))
        check(len(ctrl) == len(test) == a["rounds"] >= 12, "Incomplete timing")
        check(all(np.isfinite(t) and t > 0 for t in ctrl + test), "Invalid timing")
        savings = [100 * (1 - t / c) for c, t in zip(ctrl, test, strict=True)]
        saved = median(savings)
        row.update(
            control_ms=median(ctrl),
            reuse_ms=median(test),
            speedup=median(ctrl) / median(test),
            median_savings_pct=saved,
            wins=sum(t > 0 for t in savings),
            mad_pct=median(abs(t - saved) for t in savings),
        )
    return a


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("mac")
    p.add_argument("cuda")
    p.add_argument("out", type=Path)
    args = p.parse_args()
    data = verify(args.mac, args.cuda)
    args.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
