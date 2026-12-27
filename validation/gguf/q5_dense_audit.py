"""CPU-only storage audit of an exact four-bit base plus high-bit exceptions."""

import argparse
import json
from pathlib import Path

import numpy as np


def audit(raw):
    """Predict high bits for codes 8..23, with a reversible mask per 32 codes.

    A side stream stores a one-byte count and one byte per exception, or a
    marker and the dense four-byte mask if cheaper. The header and low codes
    are unchanged. The estimate excludes indexing, alignment and GPU work.
    """
    if raw.dtype != np.uint8 or raw.ndim != 2 or raw.shape[1] != 176:
        raise ValueError("Expected 176-byte Q5_K blocks")
    high = raw[:, 16:48]
    low = raw[:, 48:].reshape(-1, 4, 32)
    hist = np.zeros(33, dtype=np.int64)
    values = np.zeros(32, dtype=np.int64)
    recovered = np.zeros_like(high)
    for group in range(8):
        nibble = (low[:, group // 2] >> (4 * (group % 2))) & 15
        sign = (high >> group) & 1
        values += np.bincount((nibble | (sign << 4)).ravel(), minlength=32)
        predicted = (nibble < 8).astype(np.uint8)
        exceptions = sign ^ predicted
        hist += np.bincount(exceptions.sum(axis=1, dtype=np.int32), minlength=33)
        # Check both forms against the actual bitplane in the GGUF.
        mask = np.packbits(exceptions, axis=1, bitorder="little")
        restored = np.unpackbits(mask, axis=1, bitorder="little")
        rare = exceptions.sum(axis=1) < 4
        positions = np.nonzero(exceptions[rare])
        sparse = np.zeros_like(exceptions[rare])
        sparse[positions] = 1
        restored[rare] = sparse
        recovered |= (predicted ^ restored) << group
    if not np.array_equal(recovered, high):
        raise ValueError("High-bit recovery failed")
    return hist, values


def summarize(hist, values):
    n = int(hist.sum())
    blocks = n // 8
    if not n or n % 8 or values.sum() != blocks * 256:
        raise ValueError("Missing or inconsistent Q5_K payload")
    counts = np.arange(33)
    # Also price a 2-bit selector per group with count 0/1/2 or dense mask.
    # Grant free random access for this optimistic, tightly packed estimate.
    stream = int(hist @ (1 + np.minimum(counts, 4)))
    tight = int(hist @ (2 + np.where(counts < 3, counts * 5, 32)))
    p = values[values > 0] / values.sum()
    return dict(
        blocks=blocks,
        weights=blocks * 256,
        groups=n,
        original_bytes=blocks * 176,
        exceptions=int(hist @ counts),
        groups_clean=int(hist[0]),
        original_high_bytes=blocks * 32,
        byte_side_bytes=stream,
        byte_total_bytes=blocks * 144 + stream,
        tight_side_bits=tight,
        tight_total_bytes=blocks * 144 + (tight + 7) // 8,
        empirical_bits_per_code=float(-np.sum(p * np.log2(p))),
        exceptions_per_group=hist.tolist(),
        code_counts=values.tolist(),
    )


def collect(shards, cols, rows):
    from gguf import GGUFReader

    hist = np.zeros(33, dtype=np.int64)
    values = np.zeros(32, dtype=np.int64)
    matrices = {}
    for path in shards:
        reader = GGUFReader(str(path), mode="r")
        for t in reader.tensors:
            if t.tensor_type.name != "Q5_K" or tuple(t.shape) != (cols, rows):
                continue
            if t.name in matrices:
                raise ValueError("Duplicate matrix")
            h, v = audit(t.data.reshape(-1, 176))
            hist += h
            values += v
            matrices[t.name] = int(h.sum())
    return dict(
        shape=[cols, rows], groups_by_matrix=matrices, **summarize(hist, values)
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("shards", nargs="+", type=Path)
    p.add_argument("--cols", type=int, default=2048)
    p.add_argument("--rows", type=int, default=12288)
    args = p.parse_args()
    print(json.dumps(collect(args.shards, args.cols, args.rows), indent=2))
