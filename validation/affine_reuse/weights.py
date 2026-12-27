"""Read only selected packed matrices, without materializing the whole checkpoint."""

from pathlib import Path
import json
import hashlib
import math
import os
import numpy as np


class Checkpoint:
    def __init__(self, directory, layer):
        self.directory = Path(directory)
        self.prefix = f"language_model.model.layers.{layer}."
        self.config = json.loads((self.directory / "config.json").read_text())[
            "quantization"
        ]
        self.index = json.loads(
            (self.directory / "model.safetensors.index.json").read_text()
        )["weight_map"]
        self.hashes = {}

    def read(self, component, expert=None):
        name = self.prefix + component
        q = self.config.get(name, self.config)
        if (q["group_size"], q["bits"], q["mode"]) != (64, 4, "affine"):
            raise ValueError("Not an affine 4-bit group-64 projection")
        output = []
        for field, expected, dtype in (
            ("weight", "U32", "<u4"),
            ("scales", "BF16", "<u2"),
            ("biases", "BF16", "<u2"),
        ):
            key = f"{name}.{field}"
            path = (self.directory / self.index[key]).resolve(strict=True)
            if path.parent != self.directory.resolve():
                raise ValueError("Invalid shard location")
            with path.open("rb") as fp:
                size = int.from_bytes(fp.read(8), "little")
                if not 0 < size <= 16_000_000:
                    raise ValueError("Invalid shard header")
                meta = json.loads(fp.read(size))[key]
                shape = meta["shape"]
                lo, hi = meta["data_offsets"]
                if (
                    meta["dtype"] != expected
                    or len(shape) not in (2, 3)
                    or any(type(d) is not int or d <= 0 for d in shape)
                    or type(lo) is not int
                    or type(hi) is not int
                    or lo < 0
                    or hi + size + 8 > os.fstat(fp.fileno()).st_size
                    or hi - lo != math.prod(shape) * np.dtype(dtype).itemsize
                ):
                    raise ValueError("Invalid storage")
                if expert is not None:
                    if len(shape) != 3 or not 0 <= expert < shape[0]:
                        raise IndexError(expert)
                    span = (hi - lo) // shape[0]
                    lo += expert * span
                    hi = lo + span
                    shape = shape[1:]
                fp.seek(8 + size + lo)
                x = np.fromfile(
                    fp, dtype=dtype, count=(hi - lo) // np.dtype(dtype).itemsize
                ).reshape(shape)
                identity = key if expert is None else f"{key}[{expert}]"
                self.hashes[identity] = hashlib.sha256(x).hexdigest()
                output.append(x)
        w, s, b = output
        if (
            s.shape != b.shape
            or s.shape[:-1] != w.shape[:-1]
            or s.shape[-1] * 8 != w.shape[-1]
        ):
            raise ValueError("Invalid affine projection scale layout")
        return output

    @staticmethod
    def inputs(tokens, width, seed=8712):
        # Exactly representable FP32 inputs, deterministic on all hosts.
        rng = np.random.Generator(np.random.PCG64(seed + tokens))
        return rng.integers(-32768, 32768, (tokens, width), dtype=np.int32).astype(
            np.float32
        ) * np.float32(2**-14)


def unpack(data):
    w, s, b = data

    def expand(t):
        return (t.astype(np.uint32) << 16).view(np.float32).repeat(64, axis=-1)

    codes = ((w[..., None] >> (4 * np.arange(8, dtype=np.uint32))) & 15).reshape(
        *w.shape[:-1], -1
    )
    return codes.astype(np.float32) * expand(s) + expand(b)
