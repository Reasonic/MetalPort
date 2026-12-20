"""Test cached decoder projections against native MPS on pinned checkpoints.

The pass criterion is identical FP32 bits on new inputs after preparation.
Cold calls, warm packed calls and rejected candidates are reported separately.
"""

import argparse
from collections import Counter
import json
import os
from pathlib import Path

from safetensors import safe_open
import torch
from torch.nn.functional import linear

import metalport
from metalport.benchmark import runtime_info
from metalport.linear_cache import LinearCache
from fetch_ports import DATA, LOCK, digest


@torch.no_grad()
def exercise(weight, batch, bias, count):
    rows, width = weight.shape
    offset = torch.nn.Parameter(torch.randn(rows, device="mps")) if bias else None
    cache = LinearCache()
    assert cache.enabled
    packed = 0
    for i in range(count + 1):
        x = torch.randn((batch + 1, width), device="mps")[1:]
        if i % 2:
            x = x.reshape(1, batch, width)
        gold = linear(x, weight, offset)
        with metalport.enable("mps", pack_linear=cache) as state:
            out = linear(x, weight, offset)
        hot = state.counts["linear/packed"]
        assert hot in (0, 1) and (i or not hot)
        packed += hot
        assert torch.equal(gold.view(torch.int32), out.view(torch.int32)), (
            i,
            batch,
            bias,
            hot,
        )
    return dict(cold=1, warm=count, packed=packed, other=count - packed)


def measure(name, seed, count):
    path = DATA / name / "model.safetensors"
    meta = LOCK[name]["files"]["model.safetensors"]
    assert digest(path, meta["hash"]) == meta["digest"]
    torch.manual_seed(seed)
    info = runtime_info(torch)
    totals = Counter()
    cases = []
    with safe_open(path, framework="pt") as weights:
        for key in sorted(weights.keys()):
            spec = weights.get_slice(key)
            dims = spec.get_shape()
            if (
                len(dims) != 2
                or any(v % 128 for v in dims)
                or spec.get_dtype() != "BF16"
            ):
                continue
            weight = torch.nn.Parameter(weights.get_tensor(key).float().to("mps"))
            for bias in (True, False):
                if weight.numel() < (65536 if bias else 524288):
                    continue
                for batch in (1, 2, 4, 8):
                    try:
                        row = exercise(weight, batch, bias, count)
                    except AssertionError as exc:
                        raise AssertionError((name, key, dims, batch, bias)) from exc
                    totals.update(row)
                    cases.append(
                        dict(key=key, dims=dims, bias=bias, batch=batch, **row)
                    )
            del weight
            if len(cases) % 128 == 0:
                print(name, len(cases), dict(totals), flush=True)
    torch.mps.synchronize()
    assert runtime_info(torch) == info and totals["packed"] > 0
    assert digest(path, meta["hash"]) == meta["digest"]
    return dict(
        model=name,
        software=info,
        weights=meta,
        seed=seed,
        count=count,
        totals=totals,
        cases=cases,
        implicit_fallback=False,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=("qwen", "qwen3", "gemma"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--seed", type=int, default=18211000)
    parser.add_argument("--count", type=int, default=32)
    args = parser.parse_args()
    if (
        not __debug__
        or args.count < 2
        or os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") != "0"
    ):
        parser.error(
            "Enable assertions, disable MPS fallback and request at least two additional inputs"
        )
    torch.set_num_threads(1)
    r = measure(args.model, args.seed, args.count)
    args.output.write_text(json.dumps(r, separators=(",", ":")) + "\n")
    print(dict(r["totals"]))
