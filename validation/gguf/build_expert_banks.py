"""Pair two independent SIMD groups without combining any FP32 reductions."""

from .build_decode_rows import MV, DEVICE
from .build_moe import build_variants, replace_once
from .build_replay_conv import HASHES, patch_sources as replay
from .build_verify_routes import ID_PIPELINE

MODES = ("fused", "cache", "staged", "adjacent", "narrow", "wide")
# (independent rows per SIMD group, groups per threadgroup)
WIDTHS = {
    "plain4": (4, 2),
    "wide": (4, 2),
    "plain8": (8, 2),
    "eight": (8, 2),
    "plain_team": (4, 4),
    "team": (4, 4),
    "plain_large": (4, 8),
    "large": (4, 8),
    "plain_one": (4, 1),
    "staged4": (4, 2),
}
WIDE = ("fused", *WIDTHS)

PAIR = """
    // Pair consecutive occurrences of the same expert in slot order.
    // In a pair the slot rank selects a row half, sg selects a token.
    const uint current = tgpig.z;
    const int own = ((device const int *)(ids+(current/8)*args.nbi1))[current%8];
    const int candidate = ((device const int *)(ids+(tiisg/8)*args.nbi1))[tiisg%8];
    const uint bits = simd_sum(candidate == own ? (1u << tiisg) : 0u);
    const uint bit = 1u << current;
    const uint before = bits & (bit-1);
    const uint after = bits & ~(bit | (bit-1));
    const bool odd = (popcount(before) & 1u) != 0;
    const bool paired = own >= 0 && (odd || after != 0);
    const ushort lane_row = paired ? ushort(odd) : sgitg;
    if (paired && sgitg == 1) tgpig.z = odd ? 31u-clz(before) : ctz(after);
"""
STAGE = """
    // Both SIMD groups cooperate on a single copy of the matching weight rows.
    threadgroup uint * local = (threadgroup uint *)(shmem + 128);
    const device uint * words = (const device uint *)(src0 + offset0);
    for (uint i = (sg*32+tiisg); i < NR0*args.nb01/4; i += 64)
        local[i] = words[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup const block_iq4_xs * x = (threadgroup const block_iq4_xs *)local;
"""


def stage(shader):
    start = shader.index(
        "template<int NR0, typename args_t>\nvoid kernel_mul_mv_iq4_xs_f32_impl("
    )
    kernel = shader[start : shader.index("\n}", start) + 2]
    kernel = replace_once(kernel, "kernel_mul_mv_iq4_xs_f32_impl", "mp_shared_iq")
    kernel = replace_once(kernel, "ushort sgitg) {", "ushort sgitg, ushort sg) {")
    kernel = replace_once(
        kernel,
        "    device const block_iq4_xs * x = (device const block_iq4_xs *) (src0 + offset0);",
        STAGE,
    )
    kernel = kernel.replace(
        "device const block_iq4_xs & xb", "threadgroup const block_iq4_xs & xb"
    ).replace("device const uint32_t *", "threadgroup const uint32_t *")
    return kernel


def patch_sources(raw, mode):
    if mode not in MODES and mode not in WIDE:
        raise ValueError(mode)
    src = replay(raw, "fused")
    if mode == "fused":
        return src
    rows, groups = WIDTHS.get(mode, (1 if mode == "narrow" else 2, 2))
    staged = mode in ("staged", "staged4")
    s = src[MV]
    start = s.index("kernel void kernel_mul_mv_id(")
    kernel = s[start : s.index("\n}", start) + 2]
    kernel = kernel.replace("kernel_mul_mv_id(", "kernel_mul_mv_id_iq4_xs_f32_banks(")
    anchor = "    const int iid1 = tgpig.z/args.nei0;"
    mapping = PAIR
    if mode.startswith("plain"):
        mapping = "    const ushort lane_row = sgitg;\n"
    if groups > 2:
        mapping = mapping.replace("ushort(odd)", "ushort((sgitg/2)*2+odd)").replace(
            "sgitg == 1", "(sgitg%2) == 1"
        )
    if mode == "adjacent":
        # Keep the same unmodified row groups but interleave neighboring slots.
        mapping = (
            """
    const uint groups = args.ne01/(2*args.nr0);
    const uint index = tgpig.z*groups + tgpig.x;
    tgpig.z = (index/8)%32;
    tgpig.x = (index/256)*8 + index%8;
"""
            + PAIR
        )
    kernel = replace_once(kernel, anchor, mapping + anchor)
    end = kernel.index("    disp_fn(")
    kernel = kernel[:end]
    if staged:
        kernel = (
            stage(s)
            + "\n"
            + kernel
            + """
    if (paired) {
        mp_shared_iq<MP_BANK_ROWS>(args0, src0_cur, src1_cur, dst_cur, shmem, tgpig, tiisg, lane_row, sgitg);
        return;
    }
"""
        )
    kernel += f"""
    kernel_mul_mv_iq4_xs_f32_impl<{rows}>(args0, src0_cur, src1_cur, dst_cur, shmem, tgpig, tiisg, lane_row);
}}
"""
    src[MV] = s + "\n" + kernel.replace("MP_BANK_ROWS", str(rows))
    src[DEVICE] = replace_once(
        src[DEVICE],
        ID_PIPELINE,
        f"""
    if (tsrc0 == GGML_TYPE_IQ4_XS && tsrc1 == GGML_TYPE_F32 && nsg == 2 &&
        ne00 >= 256 && ne00 <= 2048 && ne00%256 == 0 && ne01%{32 if mode == "adjacent" else groups * rows} == 0 &&
        ne11 == 1 && ne12 == 4 && ne13 == 1 && ggml_is_contiguous(op) &&
        ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op->src[1]) &&
        op->src[2]->type == GGML_TYPE_I32 && op->src[2]->ne[0] == 8 && op->src[2]->ne[1] == 4 &&
        op->src[2]->nb[0] == 4 && op->src[2]->nb[1]%4 == 0) {{
        nsg = {groups};
        nr0 = {rows};
        suffix = "_banks";
        smem = {"128+nr0*op->src[0]->nb[1]" if staged else "128"};
    }}
"""
        + ID_PIPELINE,
    )
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
