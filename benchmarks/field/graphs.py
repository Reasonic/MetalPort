"""Replay a gated MLP from local Qwen weights with new inputs and changing state."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import time

import torch
from torch.nn import functional as F

from metalport.benchmark import runtime_info
from metalport.graph import CUDAGraph, graph


def check(path, dtype, rows, count):
    from safetensors import safe_open

    prefix = "model.layers.0.mlp."
    with safe_open(path, framework="pt") as f:
        embeddings = f.get_tensor("model.embed_tokens.weight")[:8192].float()
        scale = f.get_tensor("model.layers.0.input_layernorm.weight").float()
        weights = [f.get_tensor(prefix + part + "_proj.weight").to(device="mps", dtype=dtype)
                   for part in ("gate", "up", "down")]
    gate, up, down = weights
    embeddings = F.rms_norm(embeddings, (scale.numel(),), scale, 1e-6).to(dtype)
    x = torch.empty((rows, scale.numel()), dtype=dtype, device="mps")
    state = torch.zeros_like(x)
    expected = torch.zeros_like(x)
    calls = 0

    def run(a):
        nonlocal calls
        calls += 1
        return F.linear(F.silu(F.linear(a, gate)) * F.linear(a, up), down)

    handle = CUDAGraph()
    with graph(handle):
        branch = run(x)
        output = branch + state
        state.copy_(x)
    pointers = [v.data_ptr() for v in (x, state, branch, output)]
    worst = 0.0
    worst_abs = 0.0
    identical = 0
    for i in range(count):
        offset = (i * 37) % (len(embeddings) - rows + 1)
        x.copy_(embeddings.narrow(0, offset, rows))
        handle.replay()
        assert calls == 1 + i
        assert pointers == [v.data_ptr() for v in (x, state, branch, output)]
        assert torch.equal(state, x)
        ref = run(x)
        exact = True
        for got, want in ((branch, ref), (output, ref + expected)):
            actual = got.cpu().float()
            target = want.cpu().float()
            diff = actual - target
            assert torch.isfinite(diff).all()
            worst_abs = max(worst_abs, diff.abs().max().item())
            relative = (diff.norm() / target.norm().clamp_min(1e-12)).item()
            worst = max(worst, relative)
            exact &= torch.equal(actual, target)
        identical += int(exact)
        expected.copy_(x)
    handle.reset()
    return dict(rows=rows, width=scale.numel(), intermediate=up.size(0),
                dtype=str(dtype), count=count, exact=identical, max_abs=worst_abs,
                max_relative=worst, stable_addresses=True, state_exact=True,
                passed=worst <= (0.002 if dtype == torch.float16 else 0.00005))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("weights", type=Path, nargs="+")
    p.add_argument("--count", type=int, default=64)
    p.add_argument("--rows", type=int, nargs="+", default=[1, 17, 128])
    a = p.parse_args()
    assert __debug__ and a.count > 0 and all(1 <= n <= 8192 for n in a.rows)
    assert os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
    info = runtime_info(torch)
    torch.set_num_threads(1)
    start = time.monotonic()
    results = []
    with torch.inference_mode():
        for path in a.weights:
            with path.open("rb") as f:
                digest = hashlib.file_digest(f, "sha256").hexdigest()
            for n in a.rows:
                for dtype in (torch.float16, torch.float32):
                    row = check(path, dtype, n, a.count)
                    results.append(dict(weights_sha256=digest, **row))
                    print(row, flush=True)
    assert info == runtime_info(torch)
    a.dest.write_text(json.dumps(dict(software=info, seconds=time.monotonic()-start,
                                      results=results), indent=2, allow_nan=False) + "\n")
    if not all(r["passed"] for r in results):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
