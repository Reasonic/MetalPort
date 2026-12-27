"""Eliminate the second activation staging step on full compact expert panels."""
from . import build_long_gate
from .build_moe import build_variants, replace_once
from .build_prefill_v2 import MATMUL
from .build_short_q6 import HASHES

MODES = ("control", "proofDirectDown")


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = build_long_gate.patch_sources(raw, "longGateLaunch")
    if mode == "control":
        return src
    s = src[MATMUL]
    i = s.index("kernel void kernel_mp_compact_down(")
    j = s.index("\n}", i)
    body = s[i:j]
    # The producer has written FP16 rows in route order. Let the matrix
    # hardware read them directly and preserve the original FP32 scatter.
    a = body.index("        // Clamp inactive lanes")
    k = body.index("        threadgroup S0 * weights", a)
    tile = body.index("        using WeightTile", k)
    shape = body.index("        const auto shape", tile)
    desc = body.index("        mpp::tensor_ops::matmul2d<", shape)
    load = body.index("            // Fetch both rows", desc)
    unpack = body.index("            S0_4x4 pack;", load)
    scratch = body.index("            *(threadgroup S1_2x4 *)(tokens", unpack)
    run = body.index("            mm.run(a0, w, sum0);", scratch)
    end = body.index("        }\n\n        threadgroup_barrier", run)
    if body.count("mm.run(") != 4 or "S1 = half;" not in body:
        raise ValueError("Unexpected compact down layout")
    packed = replace_once(body[tile:shape], "tensor<threadgroup S1,", "tensor<device S1,")
    direct = (
        "        threadgroup S0 * weights = (threadgroup S0 *)shmem;\n"
        + packed + body[desc:load] + body[unpack:scratch]
        + """            threadgroup_barrier(mem_flags::mem_threadgroup);
            device half * first_token = (device half *)src1 + ulong(offset)*args.ne00 + k;
            const auto shape = dextents<int32_t, 2>(32, 16);
            const auto stride = array<int32_t, 2>({1, int(args.ne00)});
"""
    )
    for t in range(4):
        direct += f"""            auto a{t} = InputTile(first_token + {16*t}*args.ne00, shape, stride);
            mm.run(a{t}, w, sum{t});
"""
    direct += body[end:]
    # Bounded full tiles only. The original clamped loader handles every tail.
    src[MATMUL] = s[:i] + body[:a] + """
        if (count == 64 && args.ne00 % 32 == 0 && args.ne00 <= 16384) {
""" + direct + """
            return;
        }
""" + body[a:] + s[j:]
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
