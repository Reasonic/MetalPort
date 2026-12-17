"""Compare BTHD attention with the same inputs and independent CPU references."""

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch
import torch.nn.functional as F

import metalport
from metalport.attention import flash_attn_func
from metalport.benchmark import runtime_info
from metalport.compiler import hf_backend
from metalport.runtime import session


@torch.inference_mode()
def run(dtype, m, n, h, g, d, style):
    b = 3 if style == "padded" else 1
    gen = torch.Generator().manual_seed(126)
    q, k, v = [
        torch.randn(b, t, heads, d, generator=gen).to(dtype)
        for t, heads in ((m, h), (n, g), (n, g))
    ]
    positions = torch.arange(n)
    visible = positions <= torch.arange(n - m, n)[:, None]
    valid = positions >= (torch.arange(b)[:, None] * (n // 4))
    mask = valid[:, None, None, :] & visible
    args = [x.transpose(1, 2) for x in (q, k, v)]
    ref = (
        F.scaled_dot_product_attention(
            *(x.double() for x in args), attn_mask=mask, enable_gqa=True
        )
        .transpose(1, 2)
        .masked_fill(~valid[:, -m:, None, None], 0)
    )
    q, k, v = [x.to("mps") for x in (q, k, v)]
    args = [x.transpose(1, 2) for x in (q, k, v)]
    mask = mask.to("mps")
    if m == 1 and style != "padded" and dtype == torch.float32:
        mask = None
    pad = valid[:, None, None, :].to("mps") if style == "padded" else None

    def native():
        y = F.scaled_dot_product_attention(*args, attn_mask=mask, enable_gqa=True)
        if pad is not None:
            y = y.masked_fill(~pad[..., -m:].transpose(-1, -2), 0)
        return y.transpose(1, 2).contiguous()

    def candidate():
        if style == "flash":
            return flash_attn_func(q, k, v, causal=True)
        return hf_backend._run(*args, pad, None, True).transpose(1, 2).contiguous()

    paths = {"native": native, "metalport": candidate}
    times = {k: [] for k in paths}
    errors = {}
    for i in range(6):
        order = list(paths)[:: (-1 if i % 2 else 1)]
        for name in order:
            fn = paths[name]
            context = metalport.enable if style == "flash" else session

            with context("mps") if name == "metalport" else nullcontext():
                for _ in range(3):
                    fn()
                torch.mps.synchronize()
                samples = []
                outputs = []
                for _ in range(15):
                    start = perf_counter_ns()
                    y = fn()
                    torch.mps.synchronize()
                    samples.append((perf_counter_ns() - start) / 1e6)
                    outputs.append(y)
                err = max(
                    float((out.cpu().double() - ref).norm() / ref.norm())
                    for out in outputs
                )
                errors[name] = max(err, errors.get(name, 0.0))
                assert err < (1e-5 if dtype == torch.float32 else 1e-3), (err, name)
                times[name].append(median(samples))
    ms = {k: median(t) for k, t in times.items()}
    print(
        style,
        dtype,
        (b, m, n, h, g, d),
        *(round(v, 4) for v in ms.values()),
        flush=True,
    )
    return dict(
        style=style,
        dtype=str(dtype),
        shape=[b, m, n, h, g, d],
        median_ms=ms,
        relative_l2=errors,
        trials_ms=times,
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
    result = dict(
        software=runtime_info(torch), chip=torch.backends.mps.get_name(), rows=[]
    )
    for style, shapes in (
        (
            "flash",
            [
                (1, 1024, 16, 4, 64),
                (1, 4096, 16, 4, 64),
                (4, 4096, 16, 4, 64),
                (1, 8192, 32, 4, 128),
            ],
        ),
        ("padded", [(25, 25, 12, 12, 64), (1, 29, 16, 8, 128), (1, 4096, 16, 4, 64)]),
        (
            "compiled",
            [(25, 25, 12, 12, 64), (1, 4096, 16, 4, 64), (1, 8192, 32, 4, 128)],
        ),
    ):
        for shape in shapes:
            for dt in (torch.float32, torch.float16):
                result["rows"].append(run(dt, *shape, style))
    with args.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
