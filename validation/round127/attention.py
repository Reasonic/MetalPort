"""Paired, synchronized M5 attention latency and accuracy checks."""

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter_ns
from unittest.mock import patch
import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa

import metalport
from metalport.benchmark import runtime_info
from metalport.attention import (
    flash_attn_func,
    block_sparse_attention,
    flash_attn_with_kvcache,
)


def compare(fns, verify, repeats):
    trials = {name: [] for name in fns}
    peak_error = {name: 0.0 for name in fns}
    counts = {}
    for i in range(6):
        order = list(fns)
        if i % 2:
            order.reverse()
        offset = (i // 2) % len(order)
        for name in order[offset:] + order[:offset]:
            fn, policy = fns[name]
            with (
                patch.dict(os.environ, METALPORT_TILED_ATTENTION=policy),
                nullcontext() if name == "native" else metalport.enable("mps") as state,
            ):
                for _ in range(3):
                    fn()
                torch.mps.synchronize()
                times = []
                for _ in range(repeats):
                    t = perf_counter_ns()
                    y = fn()
                    torch.mps.synchronize()
                    times.append((perf_counter_ns() - t) * 1e-6)
                if state:
                    counts[name] = {
                        k: v
                        for k, v in state.counts.items()
                        if "tiled" in k or "rotary_append" in k
                    }
            peak_error[name] = max(peak_error[name], verify(y))
            trials[name].append(median(times))
    ms = {k: median(v) for k, v in trials.items()}
    print(ms, flush=True)
    return dict(
        median_ms=ms, trials_ms=trials, worst_relative_l2=peak_error, counts=counts
    )


def prefill(n, dt, kind):
    gen = torch.Generator().manual_seed(127)
    q, k, v = [torch.randn(1, n, 8, 64, generator=gen).to(dt) for _ in range(3)]
    mask = None
    window = (-1, -1)
    if kind == "window":
        delta = torch.arange(n)[:, None] - torch.arange(n)
        mask = (delta >= 0) & (delta <= 127)
        window = (127, 0)
    elif kind == "sparse":
        mask = torch.eye(n // 64, dtype=torch.bool)
        mask[:, 0] = True
        ptr = torch.cat((torch.zeros(1, dtype=torch.long), mask.sum(-1).cumsum(0))).to(
            "mps", torch.int32
        )
        idx = mask.nonzero()[:, 1].to("mps", torch.int32)
        mask = mask.repeat_interleave(64, 0).repeat_interleave(64, 1)
    picks = torch.linspace(0, n - 1, 33).long()
    gold = sdpa(
        q[:, picks].double().transpose(1, 2),
        k.double().transpose(1, 2),
        v.double().transpose(1, 2),
        attn_mask=None if mask is None else mask[picks],
    ).transpose(1, 2)
    q, k, v = (x.to("mps") for x in (q, k, v))
    if mask is not None:
        mask = mask.to("mps")

    def native():
        return (
            sdpa(
                q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2), attn_mask=mask
            )
            .transpose(1, 2)
            .contiguous()
        )

    def mp():
        if kind == "sparse":
            return block_sparse_attention(q, k, v, ptr, idx, 64)
        return flash_attn_func(q, k, v, window_size=window)

    def verify(y):
        data = y.cpu().double()
        assert data.isfinite().all()
        err = float((data[:, picks] - gold).norm() / gold.norm())
        assert (
            err < {torch.float32: 1e-5, torch.float16: 0.001, torch.bfloat16: 0.006}[dt]
        ), (dt, kind, n, err)
        return err

    opt = "1" if kind == "dense" else "auto"
    row = compare(
        {"native": (native, "0"), "off": (mp, "0"), "candidate": (mp, opt)},
        verify,
        7 if n <= 1024 else 3,
    )
    return dict(case=kind, policy=opt, dtype=str(dt), tokens=n, **row)


def cache(n, h, g, d, dt, inter):
    gen = torch.Generator().manual_seed(127)
    q, k, v, kc, vc = [
        torch.randn(1, t, h0, d, generator=gen).to("mps", dt)
        for t, h0 in ((1, h), (1, g), (1, g), (n + 2, g), (n + 2, g))
    ]
    cos, sin = [torch.randn(n + 1, d // 2, generator=gen).to("mps") for _ in range(2)]

    def mp():
        return flash_attn_with_kvcache(
            q, kc, vc, k, v, cos, sin, n, rotary_interleaved=inter
        )

    with patch.dict(os.environ, METALPORT_TILED_ATTENTION="0"):
        ref = mp()
        rk, rv = kc.clone(), vc.clone()

    def verify(y):
        assert torch.equal(ref, y) and torch.equal(kc, rk) and torch.equal(vc, rv)
        kc[:, n].fill_(torch.nan)
        vc[:, n].fill_(torch.nan)
        return 0.0

    row = compare({"off": (mp, "0"), "candidate": (mp, "auto")}, verify, 13)
    assert row["counts"]["candidate"]["attention/rotary_append"] == 16
    return dict(
        case="append",
        tokens=n,
        dtype=str(dt),
        heads=h,
        kv_heads=g,
        width=d,
        interleaved=inter,
        **row,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    assert (
        __debug__
        and not args.out.exists()
        and os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] == "0"
    )
    torch.set_num_threads(1)
    with torch.inference_mode():
        rows = [prefill(n, torch.float32, "dense") for n in (64, 256, 1024, 2048, 4096)]
        for dt in (torch.float16, torch.bfloat16):
            for style in ("dense", "window", "sparse"):
                rows.append(prefill(1024, dt, style))
        for dt in (torch.float16, torch.float32):
            for shape in ((1024, 16, 4, 64), (4096, 14, 2, 64), (8191, 32, 4, 128)):
                for inter in (False, True):
                    rows.append(cache(*shape, dt, inter))
    result = dict(
        software=runtime_info(torch), chip=torch.backends.mps.get_name(), rows=rows
    )
    args.out.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
