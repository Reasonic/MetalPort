"""Drain compact IQ4_XS gate/up and Q4_K down accumulators into 8 KiB."""

from textwrap import indent
from . import build_proof
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_prefill_v2 import MATMUL
from .build_short_q6 import HASHES

MODES = ("control", "panelDrain")
GATE = "kernel_mp_compact_glu"
DOWN = "kernel_mp_compact_down"
ALLOCATION = "const size_t smem = wide ? 64*64*sizeof(float) : pipeline.smem;"
REDUCED = """const size_t smem = next_down ? 32*64*sizeof(float) :
                (wide ? 64*64*sizeof(float) : pipeline.smem);"""
BARRIER = "threadgroup_barrier(mem_flags::mem_threadgroup);"


def drain(shader, name):
    marker = f"kernel void {name}("
    if name not in (GATE, DOWN) or shader.count(marker) != 1:
        raise ValueError("Expected a single supported compact kernel")
    start = shader.index(marker)
    end = shader.index("\n}", start)
    body = shader[start:end]
    gate = name == GATE
    pad = "    " if gate else "        "
    divisor, step = (8, 16) if gate else (16, 8)
    # Both kernels alias two 64x32 FP16 matrices with their FP32 output.
    # Check this before changing the shared host allocation.
    checks = [
        "const uint count = descriptor[2];",
        "matmul2d_descriptor(16, 64, 32, false, true, false,",
        "auto a3 = InputTile(tokens + 48*32,  shape);",
        "if (count > 48) mm.run(a3, w, sum3);",
        "auto out1 = OutputTile(result + 16*64, out_shape);",
        "auto out3 = OutputTile(result + 48*64, out_shape);",
        "if (count > 32) sum2.store(out2);",
        "if (count > 48) sum3.store(out3);",
    ]
    if gate:
        checks.extend(
            [
                "threadgroup half * weights =",
                "shmem + 64*32*sizeof(half)",
                "ulong(offset+r)*args.ne0 + first",
                "pair = result + r*64 + x;",
            ]
        )
    else:
        checks.extend(
            [
                "using S0 = half;",
                "using S1 = half;",
                "shmem + 64*32*sizeof(S0)",
                "ids[offset + r]",
                "result + r*64 + x",
                "result[r*64 + j]",
            ]
        )
    if any(body.count(anchor) != 1 for anchor in checks):
        raise ValueError(f"Unexpected {name} memory layout")
    cut = body.index(pad + "auto out2 =")
    loop = f"for (uint r = tiitg/{divisor}; r < count; r += {step})"
    scatter = body[body.index(pad + loop) :]
    first = replace_once(scatter, "r < count", "r < min(count, 32u)")
    # Keep r global within the descriptor for all token, slot and destination
    # addresses. Rebase only the output scratch, including scalar column tails.
    second = replace_once(scatter, "uint r = tiitg/", "uint r = 32u + tiitg/")
    second = replace_once(second, "result + r*64", "result + (r-32u)*64")
    if not gate:
        second = replace_once(second, "result[r*64", "result[(r-32u)*64")
    if "r*64" in second:
        raise ValueError("Unrebased result address")
    # The first barrier before out0 already retires the final K slice.
    # Every thread leaves the first scatter before either tile is reused.
    replacement = (
        body[:cut]
        + pad
        + "sum0.store(out0);\n"
        + pad
        + "if (count > 16) sum1.store(out1);\n"
        + pad
        + BARRIER
        + "\n"
        + first
        + "\n"
        + pad
        + "if (count > 32) {\n"
        + pad
        + "    "
        + BARRIER
        + "\n"
        + pad
        + "    sum2.store(out0);\n"
        + pad
        + "    if (count > 48) sum3.store(out1);\n"
        + pad
        + "    "
        + BARRIER
        + "\n"
        + indent(second, "    ")
        + "\n"
        + pad
        + "}"
    )
    return shader[:start] + replacement + shader[end:]


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = build_proof.patch_sources(raw, "control")
    if mode == "control":
        return src
    host = src[HOST]
    for marker in (
        f'next_down ? "{GATE}"',
        f'const char * name = "{DOWN}";',
        "next_down = ctx->node(idx+3);",
        "ggml_metal_encoder_set_threadgroup_memory_size(enc,smem,0);",
    ):
        if marker not in host:
            raise ValueError("Compact pipeline or scratch binding changed")
    src[MATMUL] = drain(drain(src[MATMUL], GATE), DOWN)
    src[HOST] = replace_once(host, ALLOCATION, REDUCED)
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
