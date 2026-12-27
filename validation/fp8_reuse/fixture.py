"""Extract one dense projection and one routed expert from a locked local cache."""

import argparse
import json
from pathlib import Path

import numpy as np

from benchmarks.field.v3_ranges import Checkpoint


def extract(cache, dest, model):
    sources = {
        "r1": ("r1/lock.json", "r1/live/rank0.json"),
        "v3": ("streaming/bos-2.9.1-lock.json", "streaming/bos-2.9.1/rank0.json"),
    }
    lock, log = (
        json.loads((Path("evidence/field") / s).read_text()) for s in sources[model]
    )
    ckpt = Checkpoint(cache, lock=lock, model=model)
    layer, routes, _ = log["routes"][0]
    expert = routes[0][0]
    arrays = dict(model=model, revision=ckpt.revision, layer=layer, expert=expert)
    for name in ("dense", "gate", "up", "down"):
        if name == "dense":
            base, group = "model.layers.0.self_attn.q_a_proj.weight", (0, None)
        else:
            base = f"model.layers.{layer}.mlp.experts.{expert}.{name}_proj.weight"
            group = layer, expert
        for tag, suffix, dt in (("", "", "F8_E4M3"), ("_scale", "_scale_inv", "F32")):
            shard, a, b, shape, dtype = ckpt.tensors[base + suffix]
            if dtype != dt:
                raise ValueError(dtype)
            data = bytearray()
            for s, start, end in ckpt.spans(group):
                if s != shard or start >= b or end <= a:
                    continue
                lo, hi = max(start, a), min(end, b)
                if a + len(data) != lo:
                    raise ValueError("Unexpected weight range")
                with ckpt.fetch((s, start, end)).open("rb") as f:
                    f.seek(lo - start)
                    data.extend(f.read(hi - lo))
            arrays[name + tag] = np.frombuffer(
                data, dtype="<f4" if tag else "u1"
            ).reshape(shape)
    np.savez(dest, **arrays)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("cache", type=Path)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--model", choices=("r1", "v3"), default="r1")
    args = parser.parse_args()
    extract(args.cache, args.dest, args.model)
