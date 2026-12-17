"""Compare paired attention calls with fixed inputs and independent FP64 checks."""

import argparse
from contextlib import ExitStack
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter
from unittest.mock import patch

import torch

from metalport import infer_paged
from metalport.runtime import session
from metalport.sdpa_layout import checked


def reference(q, k, v):
    # Work per KV group to bound the FP64 working set without replicating KV.
    heads = q.shape[1] // k.shape[1]
    pieces = []
    for group in range(k.shape[1]):
        x = q[:, heads * group : heads * (group + 1)].double()
        a = k[:, group : group + 1].double()
        b = v[:, group : group + 1].double()
        pieces.append(((x @ a.transpose(-1, -2)) * x.size(-1) ** -0.5).softmax(-1) @ b)
    return torch.cat(pieces, 1)


def measure(data, variant):
    q, k, v = data

    def run():
        a, b = (k.contiguous(), v.contiguous()) if variant == "copy" else (k, v)
        return checked(q, a, b, enable_gqa=True)

    with ExitStack() as stack:
        if variant == "independent":
            for name in ("_tile", "_head_tile"):
                stack.enter_context(patch.object(infer_paged, name, lambda *_: None))
        torch.mps.synchronize()
        t = perf_counter()
        for _ in range(8):
            y = run()
        torch.mps.synchronize()
        return y, 1000 * (perf_counter() - t) / 8


def case(seed, dtype, h, g, n, m, d, layout):
    generator = torch.Generator().manual_seed(seed)

    def draw(*shape):
        return torch.randn(*shape, generator=generator).to(dtype)

    b = 1
    q = draw(b, h, m, d)
    if layout == "interleaved":
        kv = draw(b, n + 3, g, 2, d)
        k, v = kv[:, 1 : n + 1].unbind(3)
        k, v = k.transpose(1, 2), v.transpose(1, 2)
        kd, vd = kv.to("mps")[:, 1 : n + 1].unbind(3)
        kd, vd = kd.transpose(1, 2), vd.transpose(1, 2)
    elif layout == "prefix":
        kv = draw(2, b, g, n + 257, d)
        k, v = kv[:, :, :, :n]
        kd, vd = kv.to("mps")[:, :, :, :n]
    else:
        k, v = draw(2, b, g, n, d)
        kd, vd = k.to("mps"), v.to("mps")
    gold = reference(q, k, v)
    inputs = q.to("mps"), kd, vd
    variants = ["independent", "shared"]
    if layout != "packed":
        variants.append("copy")
    times = {key: [] for key in variants}
    with session("mps") as counts:
        for trial in range(12):
            for key in variants[:: 1 if trial % 2 == 0 else -1]:
                out, ms = measure(inputs, key)
                if trial == 0 and key == "independent":
                    first = out
                assert torch.equal(out, first), (seed, key, trial)
                if trial >= 2:
                    times[key].append(ms)
        assert counts["attention/dense_gqa_metal"] == len(variants) * 12 * 8
        assert counts["attention/strided_cache"] == (192 if layout != "packed" else 0)
        assert counts["attention/query_tile"] == (len(variants) - 1) * 12 * 8
    err = ((first.cpu().double() - gold).norm() / gold.norm()).item()
    assert err < (0.004 if dtype == torch.bfloat16 else 0.001), (seed, err)
    med = {k: median(v) for k, v in times.items()}
    print(
        seed, dtype, layout, h, g, n, m, d, round(med["independent"] / med["shared"], 2), flush=True
    )
    return dict(
        seed=seed,
        dtype=str(dtype),
        layout=layout,
        heads=h,
        groups=g,
        keys=n,
        queries=m,
        width=d,
        relative_l2=err,
        exact=True,
        median_ms=med,
        samples_ms=times,
    )


@torch.inference_mode()
def run():
    torch.set_num_threads(2)
    assert torch.backends.mps.is_available() and os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] == "0"
    # For short multi-token queries, reuse the keys across positions. For a
    # single token, reuse them within each group of adjacent query heads.
    shapes = [
        (9, 3, 2048, 1, 64),
        (14, 2, 4097, 1, 64),
        (24, 6, 4096, 1, 96),
        (32, 4, 16384, 1, 128),
        (16, 4, 4096, 2, 64),
        (12, 3, 2051, 3, 96),
        (16, 4, 8192, 4, 64),
    ]
    rows = []
    for dtype in (torch.float16, torch.bfloat16):
        for shape in shapes:
            for layout in ("packed", "prefix", "interleaved"):
                rows.append(case(12400 + len(rows), dtype, *shape, layout))
    return dict(
        chip=torch.backends.mps.get_name(), torch=torch.__version__, fallback=False, rows=rows
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if not __debug__ or args.output.exists():
        parser.error("Use a fresh path with assertions enabled")
    report = run()
    with args.output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
