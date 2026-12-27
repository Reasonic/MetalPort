"""Count duplicate and zero weights on CPU, one quantized GGUF matrix at a time."""

import argparse
from collections import Counter
import json
from pathlib import Path
import numpy as np


def inspect(tensor):
    from gguf import GGML_QUANT_SIZES
    from gguf.quants import dequantize

    values, size = GGML_QUANT_SIZES[tensor.tensor_type]
    k, m = map(int, tensor.shape)
    if k % values:
        raise ValueError("Invalid quantized width")
    width = k // values
    raw = tensor.data.reshape(m, width, size)
    # Count keys using full bytes equality. Limit each table to one matrix.
    nrows = len(set(map(bytes, raw)))
    nblocks = len(set(map(bytes, raw.reshape(-1, size))))
    counts = Counter(
        matrices=1,
        rows=m,
        blocks=m * width,
        weights=m * k,
        duplicate_rows=m - nrows,
        duplicate_blocks=m * width - nblocks,
        bytes=int(tensor.n_bytes),
        zero_blocks=0,
        zero_rows=0,
        zero_weights=0,
    )
    for first in range(0, m, 128):
        part = raw[first : first + 128]
        decoded = dequantize(part.reshape(len(part), -1), tensor.tensor_type)
        if not np.isfinite(decoded).all():
            raise ValueError("Nonfinite weights")
        zeros = decoded.reshape(len(part), width, values) == 0
        counts["zero_weights"] += int(zeros.sum())
        empty = zeros.all(axis=-1)
        counts["zero_blocks"] += int(empty.sum())
        counts["zero_rows"] += int(empty.all(axis=-1).sum())
    return counts


def scan(paths):
    from gguf import GGUFReader

    shapes = {}
    for path in paths:
        reader = GGUFReader(path)
        for t in reader.tensors:
            if (
                len(t.shape) != 2
                or t.tensor_type.name not in ("Q5_K", "Q6_K", "Q8_0")
                or t.n_bytes > 64 << 20
            ):
                continue
            key = f"{t.tensor_type.name} {int(t.shape[0])} {int(t.shape[1])}"
            shapes.setdefault(key, Counter()).update(inspect(t))
    return shapes


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path, nargs="+")
    parser.add_argument("--output", type=Path, required=True)
    a = parser.parse_args()
    if a.output.exists():
        parser.error("Choose a fresh output")
    with a.output.open("x") as f:
        json.dump(scan(a.model), f, indent=2)
