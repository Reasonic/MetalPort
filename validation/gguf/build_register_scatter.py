"""Scatter the compact down result straight from each owned accumulator slot."""
from . import build_proof
from .build_register_check import DEVICE, ERROR, HASHES
from .build_moe import build_variants
from .build_prefill_v2 import MATMUL

MODES = ("control", "registerScatter")
START = "kernel void kernel_mp_compact_down("


def scatter(i):
    return f"""
        if (count > {16*i}) {{
            for (ushort slot = 0; slot < sum{i}.get_capacity(); ++slot) {{
                if (!sum{i}.get_mask(slot)) continue;
                const auto xy = sum{i}.get_multidimensional_index(slot);
                const uint x = uint(xy[0]);
                const uint r = {16*i}u + uint(xy[1]);
                if (r < count && x < 64 && first + x < uint(args.ne0)) {{
                    const int id = ids[offset + r];
                    const ulong row = args.ne1 == args.ne20 ? ulong(id) :
                        ulong(id/args.ne20)*args.ne1 + id%args.ne20;
                    ((device float *)dst)[row*args.ne0 + first + x] = sum{i}[slot];
                }}
            }}
        }}
"""


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = build_proof.patch_sources(raw, "control")
    if mode == "registerScatter":
        s = src[MATMUL]
        a = s.index(START)
        b = s.index("\n}", a)
        start = s.rindex("        threadgroup_barrier(", a, s.index("threadgroup float * result =", a))
        if s[start:b].count(".store(out") != 4 or "ids[offset + r]" not in s[start:b]:
            raise ValueError("Unknown scatter layout")
        src[MATMUL] = s[:start]+"".join(scatter(i) for i in range(4))+s[b:]
        m = "[device newLibraryWithSource:src options:options error:&error];"
        src[DEVICE] = src[DEVICE].replace(m, m+ERROR.replace("registerCheck-", "registerScatter-"))
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
