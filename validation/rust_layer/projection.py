"""Prepare one real projection and two sets of embedding rows from a GGUF shard."""
import argparse
import hashlib
import json
from pathlib import Path

import gguf
import numpy as np


def prepare(path, dest, name, count, seed):
    reader = gguf.GGUFReader(str(path))
    tensors = {t.name: t for t in reader.tensors}
    weight, embedding = tensors[name], tensors["token_embd.weight"]
    width, output = map(int, weight.shape)
    if not (0 < width <= 8192 and 0 < output <= 32768 and 4 <= count <= 4096
            and embedding.shape[0] == width and weight.tensor_type.name in ("Q5_K", "Q6_K", "Q8_0")):
        raise ValueError("Unsupported projection or input dimensions")
    ids = np.random.default_rng(seed).integers(32, min(32000, embedding.shape[1]), (2, count))
    rows = gguf.quants.dequantize(embedding.data[ids.ravel()], embedding.tensor_type)
    x = rows.astype("<f4").reshape(2, count, width)
    w = gguf.quants.dequantize(weight.data, weight.tensor_type)
    ref = np.einsum("btk,mk->btm", x[:, :4], w, dtype=np.float64).astype("<f4")
    if not np.isfinite(x).all() or not np.isfinite(ref).all():
        raise ValueError("Invalid projection input or reference")
    dest.mkdir(exist_ok=True, parents=True)
    x.tofile(dest / "input")
    ref.tofile(dest / "reference")
    weight.data.tofile(dest / "weight")
    (dest / "config").write_text(f"projection {width} {output} {weight.tensor_type.value} {count}\n")
    meta = dict(name=reader.fields["general.name"].contents(), seed=seed, count=count,
                embedding_sha256=hashlib.sha256(x).hexdigest(),
                weights={name: dict(type=weight.tensor_type.name, shape=[width, output],
                                    sha256=hashlib.sha256(weight.data).hexdigest())})
    (dest / "manifest.json").write_text(json.dumps(meta, indent=2) + "\n")
    print(meta["name"], name, width, output, weight.tensor_type.name)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("gguf", type=Path)
    p.add_argument("dest", type=Path)
    p.add_argument("tensor")
    p.add_argument("--count", type=int, default=2048)
    p.add_argument("--seed", type=int, default=13257)
    args = p.parse_args()
    prepare(args.gguf, args.dest, args.tensor, args.count, args.seed)
