"""Paired M5 projection experiments. Use pinned BF16 weights, never round results."""

import argparse
import json
import os
from pathlib import Path
from statistics import median
from time import perf_counter

import torch
from safetensors import safe_open
from fetch_ports import DATA, LOCK, digest

CASES = [
    ("qwen", "model.layers.0.mlp.up_proj.weight"),
    ("qwen", "model.layers.0.mlp.down_proj.weight"),
    ("qwen3", "model.layers.0.self_attn.q_proj.weight"),
    ("llama", "model.layers.0.mlp.down_proj.weight"),
    ("gemma", "model.layers.0.mlp.gate_proj.weight"),
    ("qwen", "model.embed_tokens.weight"),
    ("qwen3", "lm_head.weight"),
]
HEADER = """
#include <metal_stdlib>
using namespace metal;
#pragma METAL fp math_mode(safe)
"""


def load_weights(name, key):
    with safe_open(DATA / name / "model.safetensors", framework="pt") as f:
        w = f.get_tensor(key)
        assert w.dtype == torch.bfloat16 and w.is_contiguous()
        return w.to("mps")


def verify_files():
    if not __debug__ or os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") != "0":
        raise ValueError("Enable assertions and disable implicit fallback")
    for name in sorted({n for n, _ in CASES}):
        meta = LOCK[name]["files"]["model.safetensors"]
        assert digest(DATA / name / "model.safetensors", meta["hash"]) == meta["digest"]


def variant(width, *, rows=1, fixed=False, unroll=1, raw=False):
    kind = "ushort4" if raw else "bfloat4"
    # Raw access converts the BF16 bit pattern without a float cast.
    access = "as_type<float4>(uint4(w[j]) << 16)" if raw else "float4(w[j])"
    k = width // 4 if fixed else "width"
    return (
        HEADER
        + f"""
kernel void project(device const {kind} *w,
        device const float4 *x, device float *y, constant uint &width,
        uint tid [[thread_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {{
    uint row=(tid/32)*{rows};
    float sums[{rows}]={{}};
    #pragma clang loop unroll_count({unroll})
    for(uint i=lane;i<{k};i+=32) {{
        float4 q=x[i];
        #pragma unroll
        for(uint a=0;a<{rows};a++) {{
            uint j= (row+a)*{k}+i;
            sums[a]+=dot({access},q);
        }}
    }}
    #pragma unroll
    for(uint a=0;a<{rows};a++) {{
        float value=simd_sum(sums[a]);
        if(!lane)y[row+a]=value;
    }}
}}
"""
    )


def run_pair(ref, fn, repetitions, gold, rounds=6):
    # Both paths get the same number of first and second positions.
    times = [[], []]
    sync = torch.mps.synchronize
    for trial in range(rounds + 2):
        for which in (0, 1) if trial % 2 == 0 else (1, 0):
            op = (ref, fn)[which]
            sync()
            t = perf_counter()
            for _ in range(repetitions):
                y = op()
            sync()
            elapsed = 1e6 * (perf_counter() - t) / repetitions
            if not torch.equal(y.view(torch.int32), gold.view(torch.int32)):
                if not which:
                    raise AssertionError("Control failed")
                return {"exact": False}
            if trial >= 2:
                times[which].append(elapsed)
    before, after = map(median, times)
    return dict(
        exact=True,
        base_us=before,
        candidate_us=after,
        ratio=before / after,
        wins=sum(a > b for a, b in zip(*times)),
    )


def linear_op(kernel, w, x, rows=1, group=128):
    m, k = w.shape

    def project():
        y = x.new_empty(m)
        kernel(w, x, y, k // 4, threads=m * 32 // rows, group_size=group)
        return y

    return project


def experiments(w, x):
    # Same four-element FP32 dot product and SIMD reduction as v0.29.
    for label, options in [
        ("smaller_group", dict(group=64)),
        ("larger_group", dict(group=256)),
        ("pair_rows", dict(rows=2)),
        ("four_rows", dict(rows=4)),
        ("unroll_inner", dict(unroll=4)),
        ("fixed_width", dict(fixed=True, unroll=8)),
        ("bit_expansion", dict(raw=True)),
    ]:
        group = options.pop("group", 128)
        yield (
            label,
            linear_op(
                torch.mps.compile_shader(variant(w.size(1), **options)).project,
                w,
                x,
                options.get("rows", 1),
                group,
            ),
        )


def baseline():
    # Frozen v0.29 kernel copied into the synthetic benchmark by reading the tag.
    import subprocess

    src = subprocess.check_output(
        ["git", "show", "v0.29:metalport/linear_cache.metal"],
        cwd=Path(__file__).resolve().parents[2],
        text=True,
    )
    return torch.mps.compile_shader(src).packed_linear


@torch.inference_mode()
def sweep(candidates):
    verify_files()
    torch.set_num_threads(1)
    torch.manual_seed(131)
    control = baseline()
    result = []
    for name, key in CASES:
        w = load_weights(name, key)
        x = torch.randn(w.shape[1], device="mps")
        ref = linear_op(control, w, x)
        gold = torch.nn.functional.linear(x, w.float())
        repetitions = 4 if w.numel() > 50_000_000 else 32
        runs = {}
        for label, fn in candidates(w, x):
            runs[label] = run_pair(ref, fn, repetitions, gold)
        print(
            name,
            key,
            {k: round(v.get("ratio", 0), 3) for k, v in runs.items()},
            flush=True,
        )
        result.append(
            dict(
                model=name,
                key=key,
                shape=list(w.shape),
                repetitions=repetitions,
                runs=runs,
            )
        )
        del w, x, fn, ref, gold
    return dict(
        chip=torch.backends.mps.get_name(), torch=str(torch.__version__), cases=result
    )


def save(candidates):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Choose a fresh output")
    result = sweep(candidates)
    with args.output.open("x") as f:
        json.dump(result, f, indent=2, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    save(experiments)
