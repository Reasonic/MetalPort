"""Test fixed-buffer RMSNorm and SDPA replay against chunked CPU float64 math."""
import argparse
import json
import os
from pathlib import Path

import torch
from torch.nn import functional as F

from metalport.benchmark import runtime_info
from metalport.graph import CUDAGraph, graph


# batch, heads, query rows, key rows, channels
SHAPES = ((1, 1, 1, 4096, 128), (2, 4, 17, 117, 64), (1, 2, 47, 31, 32),
          (1, 4, 128, 128, 128), (1, 1, 257, 1025, 64), (1, 1, 1024, 1024, 32))
LIMITS = {torch.float32: 5e-5, torch.float16: .002, torch.bfloat16: .012}


def reference(x, k, v, w, causal, eps):
    # Round the intermediate exactly once as required by the tensor interface.
    a = x.double()
    r = (a * torch.rsqrt(a.square().mean(-1, True) + eps) * w.double()).to(x.dtype)
    y = torch.empty_like(r)
    transposed, values = k.double().transpose(-2, -1), v.double()
    for i in range(0, x.size(2), 128):
        query = r[:, :, i:i+128].double()
        scores = (query @ transposed) * x.size(-1) ** -.5
        if causal:
            mask = torch.ones(scores.shape[-2:], dtype=torch.bool).triu(i+1)
            scores.masked_fill_(mask, -torch.inf)
        y[:, :, i:i+128] = scores.softmax(-1) @ values
    return r, y


def verify(config, dtype, causal, count, seed):
    batch, heads, m, n, d = config
    gen = torch.Generator().manual_seed(seed)
    def allocate(*dims):
        return torch.empty(dims, dtype=dtype, device="mps")

    q, k = allocate(batch, heads, m, d), allocate(batch, heads, n, d)
    v, w = torch.empty_like(k), allocate(d)
    eps = 1.e-6
    g = CUDAGraph()
    with graph(g):
        r = F.rms_norm(q, (d,), w, eps)
        y = F.scaled_dot_product_attention(r, k, v, is_causal=causal)
    buffers = (q, k, v, w, r, y)
    pointers = [t.data_ptr() for t in buffers]
    worst = [0., 0.]
    for i in range(count):
        cpu = [torch.randn(t.shape, generator=gen) for t in buffers[:4]]
        cpu[0].mul_((.001, 1., 8.)[i % 3])
        cpu[1].mul_((1., 3., .5)[i % 3])
        cpu = [t.to(dtype) for t in cpu]
        for dest, src in zip(buffers, cpu):
            dest.copy_(src)
        g.replay()
        assert pointers == [t.data_ptr() for t in buffers]
        targets = reference(*cpu, causal, eps)
        for j, (got, ref) in enumerate(zip((r, y), targets)):
            a, b = got.cpu().float(), ref.float()
            assert torch.isfinite(a).all() and torch.isfinite(b).all()
            err = ((a-b).norm() / b.norm().clamp_min(1e-12)).item()
            worst[j] = max(worst[j], err)
    g.reset()
    return dict(shape=config, dtype=str(dtype), causal=causal, seed=seed, replays=count,
                norm_max=worst[0], attention_max=worst[1], limit=LIMITS[dtype],
                passed=max(worst) <= LIMITS[dtype])


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--count", type=int, default=8)
    parser.add_argument("--seed", type=int, default=625900)
    args = parser.parse_args()
    if not __debug__ or os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") != "0" or args.count < 1:
        parser.error("Run with assertions, positive count and PYTORCH_ENABLE_MPS_FALLBACK=0")
    torch.set_num_threads(1)
    info = runtime_info(torch)
    results = []
    for shape in SHAPES:
        for dtype in LIMITS:
            for causal in (False, True):
                row = verify(shape, dtype, causal, args.count, args.seed + len(results))
                results.append(row)
                print(len(results), row["passed"], row["norm_max"], row["attention_max"], flush=True)
    assert info == runtime_info(torch)
    args.dest.write_text(json.dumps(dict(software=info, results=results), indent=2,
                                    allow_nan=False) + "\n")
    if not all(r["passed"] for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
