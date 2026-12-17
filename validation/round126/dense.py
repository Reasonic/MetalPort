"""Check the FP32 selection window across head widths and storage layouts."""

import argparse
from contextlib import nullcontext
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter_ns

import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa

import metalport
from metalport.benchmark import runtime_info


@torch.inference_mode()
def run(b, h, m, n, d, packed):
    gen = torch.Generator().manual_seed(126)

    def draw(size):
        x = torch.randn(b, size + 2, h, d, generator=gen).to("mps")
        x = x[:, 1 : 1 + size].transpose(1, 2)
        return x.contiguous() if packed else x

    tensors = (draw(m), draw(n), draw(n))
    ref = sdpa(*tensors)
    samples = {"native": [], "metalport": []}
    for i in range(6):
        for name in list(samples)[:: (-1 if i % 2 else 1)]:
            with (
                metalport.enable("mps") if name == "metalport" else nullcontext()
            ) as state:
                for _ in range(3):
                    sdpa(*tensors)
                torch.mps.synchronize()
                times = []
                for _ in range(11):
                    t = perf_counter_ns()
                    out = sdpa(*tensors)
                    torch.mps.synchronize()
                    times.append((perf_counter_ns() - t) / 1e6)
                if state:
                    assert state.counts["attention/dense_fp32"] == 14
                assert torch.equal(out, ref)
            samples[name].append(median(times))
    ms = {k: median(t) for k, t in samples.items()}
    print((b, h, m, n, d), packed, ms, flush=True)
    return dict(
        shape=[b, h, m, n, d],
        contiguous=packed,
        exact=True,
        median_ms=ms,
        trials_ms=samples,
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
    cases = [
        (1, 8, 512, 512, 32),
        (1, 8, 512, 512, 64),
        (1, 12, 384, 389, 80),
        (2, 4, 512, 512, 96),
        (2, 4, 512, 320, 128),
        (1, 12, 1024, 768, 64),
        (1, 8, 1024, 1024, 128),
        (2, 8, 256, 256, 64),
    ]
    result = dict(
        software=runtime_info(torch),
        chip=torch.backends.mps.get_name(),
        rows=[run(*shape, packed) for shape in cases for packed in (False, True)],
    )
    with args.out.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")
