"""Time full paired FP32 attention calls against native MPS, alternating order."""

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa

from metalport import enable
from metalport.attention import flash_attn_func
from metalport.benchmark import runtime_info
from metalport.runtime import session


def native(q, k, v):
    return (
        sdpa(q.transpose(1, 2), k.transpose(1, 2), v.transpose(1, 2)).transpose(1, 2).contiguous()
    )


@torch.inference_mode()
def run(size):
    gen = torch.Generator().manual_seed(108)
    inputs = [torch.randn(1, size, 8, 64, generator=gen).to("mps") for _ in range(3)]
    sync = torch.mps.synchronize
    gold = native(*inputs)
    trials = {key: [] for key in ("native", "dynamic", "adapter")}
    for i in range(9):
        order = list(trials)
        for key in order[i % 3 :] + order[: i % 3]:
            context = {
                "native": nullcontext,
                "dynamic": lambda: enable("mps"),
                "adapter": lambda: session("mps"),
            }[key]
            fn = native if key == "native" else flash_attn_func
            with context():
                for _ in range(3):
                    fn(*inputs)
                sync()
                times = []
                for _ in range(21):
                    t = perf_counter_ns()
                    y = fn(*inputs)
                    sync()
                    times.append((perf_counter_ns() - t) / 1e6)
                assert torch.equal(gold, y)
                trials[key].append(median(times))
    med = {k: median(v) for k, v in trials.items()}
    print(size, med, flush=True)
    return dict(tokens=size, median_ms=med, trial_medians_ms=trials, exact=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    assert __debug__ and os.environ["PYTORCH_ENABLE_MPS_FALLBACK"] == "0"
    torch.set_num_threads(1)
    result = dict(
        software=runtime_info(torch),
        chip=torch.backends.mps.get_name(),
        rows=[run(size) for size in (64, 256, 1024, 2048)],
    )
    with args.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
