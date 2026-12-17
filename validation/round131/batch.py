"""Compare projection reuse, fused bias, and offset reads with native MPS."""

from functools import lru_cache
import argparse
import json
from pathlib import Path

import torch
from torch.nn.functional import linear
from storage import CODE
from sweep import HEADER, CASES, load_weights, run_pair, verify_files


@lru_cache(None)
def build(n, bias):
    src = CODE.replace(
        "constant uint& width,",
        "device const float* bias, constant uint& rows, constant uint& width,",
    )
    src = src.replace("float sum=0;", "float sum[N]={};")
    src = src.replace(
        "sum+=dot(w,x[i]);",
        """
        #pragma unroll
        for(uint p=0;p<N;p++) sum[p]+=dot(w,x[p*width+i]);""",
    )
    src = src.replace(
        "float value=simd_sum(sum);",
        """
    #pragma unroll
    for(uint p=0;p<N;p++){
        float value=simd_sum(sum[p]);""",
    )
    src = src.replace(
        "y[row]=value;", "y[p*rows+row]=value" + ("+bias[row]" if bias else "") + ";}"
    )
    return torch.mps.compile_shader(
        HEADER + f"#define N {n}\n#define UNROLL 4\n#define BASE 111u\n" + src
    )


def paired(w, n, mode, reps):
    m, k = w.shape
    src = w.float()
    b = torch.randn(m, device="mps") if mode == "bias" else None
    x = (
        torch.randn(n + 1, k, device="mps")[-n:]
        if mode == "offset"
        else torch.randn(n, k, device="mps")
    )
    lo = torch.empty_like(w, dtype=torch.uint8)
    hi = torch.empty(m, k // 4, device="mps", dtype=torch.int16)
    lib = build(n, b is not None)
    lib.pack(w, lo, hi, threads=w.numel() // 4, group_size=128)

    def launch():
        y = x.new_empty(n, m)
        lib.project(
            lo,
            hi,
            src,
            x,
            y,
            b if b is not None else x,
            m,
            k // 4,
            threads=m * 32,
            group_size=128,
        )
        return y

    def ref():
        return linear(x, src, b)

    return run_pair(ref, launch, reps, ref())


@torch.no_grad()
def run():
    verify_files()
    torch.manual_seed(131)
    torch.set_num_threads(1)
    cases = []
    for name, key in CASES:
        w = load_weights(name, key)
        reps = 4 if w.numel() > 50_000_000 else 32
        runs = {}
        for n, mode in [
            (1, "plain"),
            (1, "bias"),
            (1, "offset"),
            (2, "batch"),
            (4, "batch"),
            (8, "batch"),
        ]:
            runs[f"{mode}_{n}"] = paired(w, n, mode, reps)
        print(
            name,
            key,
            {k: round(v.get("ratio", 0), 3) for k, v in runs.items()},
            flush=True,
        )
        cases.append(
            dict(model=name, key=key, shape=list(w.shape), repetitions=reps, runs=runs)
        )
        del w
    return dict(
        chip=torch.backends.mps.get_name(),
        torch=str(torch.__version__),
        baseline="native MPS",
        cases=cases,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    with args.output.open("x") as f:
        json.dump(run(), f, indent=2, allow_nan=False)
        f.write("\n")
