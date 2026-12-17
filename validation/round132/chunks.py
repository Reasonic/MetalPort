"""Compare chunked appends with ordinary Transformers DynamicLayer on MPS."""

import json
from pathlib import Path
import os
import sys
from statistics import median
from tempfile import TemporaryDirectory
from time import perf_counter
from contextlib import nullcontext

import torch
import transformers
from transformers import modeling_utils  # noqa: F401
from transformers.cache_utils import DynamicLayer

import metalport
from metalport.compiler import use_compiler
from metalport.benchmark import runtime_info


def trial(x, v, steps, enabled, folder):
    cache = DynamicLayer()
    cache.update(x[:, :, :1024], v[:, :, :1024])
    times = []
    with (
        use_compiler(reserve_kv=True) if enabled else nullcontext(),
        metalport.enable("mps", root=folder) if enabled else nullcontext() as state,
    ):
        torch.mps.synchronize()
        start = perf_counter()
        for k, val in steps:
            a, b = cache.update(k, val)
        torch.mps.synchronize()
        times.append((perf_counter() - start) * 1000)
    assert torch.equal(a, x) and torch.equal(b, v)
    if enabled:
        assert (
            state.counts["compiler/kv_reuse"] == len(steps) - 1
            and state.counts["compiler/kv_reserve"] == 1
        )
    return times[0]


@torch.inference_mode()
def run():
    torch.manual_seed(132)
    rows = []
    with TemporaryDirectory() as folder:
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            for chunk in (2, 3, 4, 8):
                x, v = [
                    torch.randn(
                        2, 1024 + chunk * 16, 4, 64, device="mps", dtype=dtype
                    ).transpose(1, 2)
                    for _ in range(2)
                ]
                steps = list(
                    zip(
                        x[:, :, 1024:].split(chunk, dim=2),
                        v[:, :, 1024:].split(chunk, dim=2),
                    )
                )
                times = [[], []]
                for i in range(8):
                    for fast in (False, True) if i % 2 == 0 else (True, False):
                        ms = trial(x, v, steps, fast, folder)
                        if i >= 2:
                            times[fast].append(ms)
                ratio = median(times[0]) / median(times[1])
                print(dtype, chunk, round(ratio, 3), flush=True)
                rows.append(
                    dict(
                        dtype=str(dtype),
                        chunk=chunk,
                        exact=True,
                        native_ms=times[0],
                        reserved_ms=times[1],
                        ratio=ratio,
                    )
                )
    return dict(
        software=runtime_info(torch),
        transformers=transformers.__version__,
        chip=torch.backends.mps.get_name(),
        cases=rows,
    )


if __name__ == "__main__":
    assert __debug__ and os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] == "0"
    path = Path(sys.argv[1])
    if path.exists() or not __debug__:
        raise ValueError("Use fresh output and enable assertions")
    path.write_text(json.dumps(run(), indent=2, allow_nan=False) + "\n")
