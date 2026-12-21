"""Exhaust the positive divisors of any materialized SM89 transpose extent.

Each chunk is independent. The optional Metal probe measures a primitive,
not a synthetic count of full kernel executions or device returns.
"""

import argparse
import hashlib
import json
import os
from pathlib import Path

import numpy as np

LIMIT = 1 << 26
WORD = 1 << 32
BIAS = (32 << 23) - 2

PROBE = """
#include <metal_stdlib>
using namespace metal;
inline float mp_flush(float x){return abs(x)<0x1p-126f ? copysign(0.f,x) : x;}
kernel void mp_recip(device uint* result, constant uint& base, uint i [[thread_position_in_grid]]) {
    ulong d=ulong(base+i);
    float a=float(d);
    uint rounded=as_type<uint>(a)+uint(ulong(a)<d);
    float reciprocal=mp_flush(1.f/mp_flush(as_type<float>(rounded)));
    result[i]=as_type<uint>(reciprocal);
}
"""


def reference(d):
    # Round d up to FP32 exactly as the integer comparison in the translation.
    f = d.astype(np.float32)
    a = (f.view(np.uint32) + (f.astype(np.uint64) < d)).view(np.float32)
    wide = a.astype(np.float64)
    assert (wide >= d).all() and (
        (a.view(np.uint32) - 1).view(np.float32).astype(np.float64) < d
    ).all()
    r = (1.0 / wide).astype(np.float32)
    # Both adjacent midpoint products have at most 49 significant bits.
    # Strict inequalities verify nearest rounding without relying on the
    # implementation of NumPy division. No input here is a midpoint.
    bits = r.view(np.uint32)
    for k in (-1, 1):
        neighbor = (bits + k if k == 1 else bits - 1).view(np.float32)
        delta = (r.astype(np.float64) + neighbor.astype(np.float64)) * wide - 2
        assert (delta * k > 0).all()
    return bits


def refinement(d, bits):
    shifted = (bits + BIAS).view(np.float32)
    assert (shifted >= 1).all() and (shifted < WORD).all()
    seed = shifted.astype(np.uint64)
    product = seed * d
    assert (product < WORD).all()
    # The 64-bit add cannot overflow: seed * product_error + seed*WORD
    # is at most WORD**2 by the Newton identity below. Compute split.
    m = seed + ((seed * (WORD - product)) >> 32)
    assert (m < WORD).all() and (m * d <= WORD).all()
    deficit = WORD - m * d
    assert (deficit <= 2 * d).all()
    return m, deficit


def sweep(limit=LIMIT, chunk=1 << 19, metal=False):
    if not __debug__:
        raise RuntimeError("Run with assertions enabled")
    assert 1 <= limit <= LIMIT and chunk > 0
    if metal:
        import torch

        assert (
            torch.backends.mps.is_available()
            and os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] == "0"
        )
        probe = torch.mps.compile_shader(PROBE).mp_recip
        device = torch.empty(chunk, device="mps", dtype=torch.int32)
        counts = [0, 0, 0]
        gpu = hashlib.sha256()
    peaks = [0, 0, 0]
    digests = [hashlib.sha256() for _ in peaks]
    for start in range(1, limit + 1, chunk):
        d = np.arange(start, min(start + chunk, limit + 1), dtype=np.uint64)
        if metal:
            probe(device, start, threads=len(d))
        near = reference(d)
        for k, bits in enumerate((near - 1, near, near + 1)):
            m, error = refinement(d, bits)
            peaks[k] = max(peaks[k], int(error.max()))
            digests[k].update(m.astype("<u4").tobytes())
        if metal:
            measured = device[: len(d)].cpu().numpy().view(np.uint32)
            gpu.update(measured.astype("<u4").tobytes())
            diff = measured.astype(np.int64) - near
            assert (abs(diff) <= 1).all(), (start, int(diff.min()), int(diff.max()))
            for j in range(3):
                counts[j] += int((diff == j - 1).sum())
    report = dict(
        limit=limit,
        word=WORD,
        bias=BIAS,
        max_deficits=peaks,
        sha256=[h.hexdigest() for h in digests],
    )
    if metal:
        report["probe"] = dict(
            torch=torch.__version__,
            implicit_fallback=False,
            ulp_counts=counts,
            sha256=gpu.hexdigest(),
            source_sha256=hashlib.sha256(PROBE.encode()).hexdigest(),
        )
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    parser.add_argument("--metal", action="store_true")
    args = parser.parse_args()
    data = sweep(metal=args.metal)
    args.output.write_text(json.dumps(data, indent=2) + "\n")
    print(data)


if __name__ == "__main__":
    main()
