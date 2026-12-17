"""Compare exact grouped attention schedules against the v0.30 tile."""

import json
from pathlib import Path
import subprocess
import sys
import os

import torch
from validation.round131.sweep import run_pair


def frozen(name):
    return subprocess.check_output(
        ["git", "show", f"v0.30:metalport/{name}.metal"], text=True
    )


def parallel(src):
    start = src.index("    for(uint r=0;r<Q_COUNT;r++) {\n        float s=lane")
    end = src.index("    if (lane>=VALUE_DIM)", start)
    return (
        src[:start].replace("float scratch[4]", "float scratch[Q_COUNT][4]")
        + """
    float s[Q_COUNT];
    #pragma unroll
    for(uint r=0;r<Q_COUNT;r++) {
        s[r]=lane<count ? scores[r][lane] : -INFINITY;
        float peak=simd_max(s[r]);
        if(!vec) scratch[r][simd]=peak;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float high[Q_COUNT], total[Q_COUNT];
    #pragma unroll
    for(uint r=0;r<Q_COUNT;r++) {
        high[r]=simd_max(vec<4 ? scratch[r][vec] : -INFINITY);
        float weight=precise::exp(high[r]==-INFINITY ? -INFINITY : s[r]-high[r]);
        scores[r][lane]=weight;
        total[r]=simd_sum(weight);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if(!vec) for(uint r=0;r<Q_COUNT;r++) scratch[r][simd]=total[r];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for(uint r=0;r<Q_COUNT;r++){
        float z=simd_sum(vec<4 ? scratch[r][vec] : 0.f);
        if(lane==0) {
            uint off=dst+r*parts*(VALUE_DIM+3);
            partials[off]=high[r];partials[off+1]=0.f;partials[off+2]=z;
        }
    }
"""
        + src[end:]
    )


def build(label, d, tile, n):
    src = frozen("query_tile")
    if "parallel" in label:
        src = parallel(src)
    if "unroll" in label:
        src = src.replace(
            "for(uint t=0;t<count;t++)",
            "#pragma clang loop unroll_count(4)\n    for(uint t=0;t<count;t++)",
        )
    if "read" in label:
        src = src.replace(
            "for(uint t=simd;t<count;t+=4)",
            "#pragma clang loop unroll_count(4)\n    for(uint t=simd;t<count;t+=4)",
        )
    if "stride" in label:
        src = src.replace("t*kn", "t*KEY_DIM").replace("t*vn", "t*VALUE_DIM")
    return torch.mps.compile_shader(
        f"""#define T float
#define DENSE 1
#define SPLIT 1
#define WIDE {int(n > 4096)}
#define KEY_DIM {d}
#define VALUE_DIM {d}
#define Q_COUNT {tile}
"""
        + frozen("infer_paged")
        + "\n"
        + src
    )


def launch(q, k, v, lib, tile):
    _, h, _, d = q.shape
    _, g, n, _ = k.shape
    parts = (n + 127) // 128

    def op():
        tmp = q.new_empty((h * parts, d + 3))
        y = torch.empty_like(q)
        lib.query_tile(
            q,
            k,
            v,
            tmp,
            parts,
            0,
            0,
            0,
            h // tile,
            g,
            d,
            n,
            d**-0.5,
            1,
            0,
            0,
            0,
            d,
            *k.stride()[:3],
            *v.stride()[:3],
            threads=h * 128 * parts // tile,
            group_size=128,
        )
        lib.merge_intervals(tmp, y, d, n, parts, 0, threads=h * 128, group_size=128)
        return y

    return op


@torch.no_grad()
def run():
    assert os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
    torch.manual_seed(132)
    cases = []
    for h, g, n, d, t in (
        (14, 2, 4097, 64, 7),
        (16, 8, 2049, 128, 2),
        (32, 4, 1537, 64, 4),
        (16, 4, 4096, 96, 4),
        (32, 4, 8193, 128, 8),
    ):
        q = torch.randn(1, h, 1, d, device="mps")
        k, v = [torch.randn(1, g, n, d, device="mps") for _ in range(2)]
        ref = launch(q, k, v, build("base", d, t, n), t)
        gold = ref()
        runs = {}
        for label in (
            "parallel",
            "unroll",
            "read",
            "stride",
            "parallel_unroll",
            "parallel_read_unroll",
            "parallel_read_unroll_stride",
        ):
            op = launch(q, k, v, build(label, d, t, n), t)
            runs[label] = run_pair(ref, op, 24, gold)
        print(
            h,
            g,
            n,
            d,
            {name: round(val.get("ratio", 0), 3) for name, val in runs.items()},
            flush=True,
        )
        cases.append(dict(heads=h, groups=g, length=n, width=d, tile=t, runs=runs))
    return dict(
        chip=torch.backends.mps.get_name(), torch=str(torch.__version__), cases=cases
    )


if __name__ == "__main__":
    with Path(sys.argv[1]).open("x") as f:
        json.dump(run(), f, indent=2, allow_nan=False)
        f.write("\n")
