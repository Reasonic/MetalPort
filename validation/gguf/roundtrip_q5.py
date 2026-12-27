"""Reconstruct each aligned 8-byte segment from a lossless layout."""

from pathlib import Path
from gguf import GGUFReader
import numpy as np
import argparse


def validate(path, width, rows):
    nb = width // 256
    d = GGUFReader(path)
    total = 0
    for t in d.tensors:
        if t.tensor_type.name != "Q5_K" or tuple(t.shape) != (width, rows):
            continue
        src = t.data.reshape(rows, nb, 176)
        for reorder in (False, True):
            panels = src.transpose(1, 0, 2) if reorder else src
            for span in (8, 16, 32, 64, 128):
                packed = np.concatenate(
                    [
                        panels[:, :, i:j].ravel()
                        for i, j in [(0, 16), (16, 48)]
                        + [(off, off + span) for off in range(48, 176, span)]
                    ]
                )
                ids = np.arange(rows * nb).reshape(rows, nb)
                if reorder:
                    ids = ids % nb * rows + ids // nb
                for off in range(0, 176, 8):
                    stride = 16 if off < 16 else 32 if off < 48 else span
                    plane = (
                        0
                        if off < 16
                        else 16
                        if off < 48
                        else 48 + (off - 48) // span * span
                    )
                    pos = plane * ids.size + ids * stride + off - plane
                    if not np.array_equal(
                        packed.view(np.uint64)[pos // 8],
                        src.view(np.uint64)[:, :, off // 8],
                    ):
                        raise ValueError("Changed weight bytes")
                total += 1
    if not total:
        raise ValueError("No matching Q5_K matrices")
    return total


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", type=Path)
    parser.add_argument("width", type=int)
    parser.add_argument("rows", type=int)
    args = parser.parse_args()
    print(validate(args.model, args.width, args.rows), "real weight layouts checked")
