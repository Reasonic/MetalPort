"""Coalesce Q4_K down weights across two 16-lane token halves."""

from .build_decode_rows import DEVICE, MV
from .build_moe import replace_once, build_variants
from .build_short_q6 import HASHES

MODES = ("control", "half2", "half4", "half8", "plain4", "quad4", "quad8")


def apply(src, mode):
    if mode not in MODES:
        raise ValueError(mode)
    if mode == "control":
        return src
    rows = int(mode[-1])
    s = src[MV]
    start = s.index("void kernel_mul_mv_q4_K_f32_lanes(")
    start = s.rindex("template<", 0, start)
    end = s.index("\n}", start) + 2
    fn = s[start:end]
    # Use the same 16 low lanes for both reductions. For matched slots
    # the two halves now read the same compressed block. The first member
    # computes the first two row groups and its peer computes the last two.
    fn = replace_once(fn, "kernel_mul_mv_q4_K_f32_lanes", "mp_down_halves")
    fn = replace_once(
        fn,
        "ushort sgitg) {",
        "ushort sgitg, bool paired, uint half_block, device char * peer_out) {",
    )
    fn = replace_once(
        fn,
        "((r0 * NSG + sgitg)*2 + tiisg/16) * nr0;",
        """(r0*NSG*2 + (paired ? 2*half_block + sgitg : 2*sgitg + tiisg/16))*nr0;""",
    )
    fn = replace_once(
        fn,
        "            dst_f32[first_row + row + nr0] = second;",
        """            if (paired) ((device float *)peer_out)[first_row + row]=second;
            else dst_f32[first_row + row + nr0] = second;""",
    )
    k = s.index("kernel void kernel_mul_mv_id_q4_K_f32_down(")
    body = s[k:]
    begin = body.index("    const ushort lane_row =")
    end = body.index("    const int iid1 =", begin)
    body = (
        body[:begin]
        + """    uint peer_slot = current;
    if (paired) peer_slot = odd ? 31u-clz(before) : ctz(after);
    // Each SIMD group has a single uniform destination pair.
    const uint input_slot = tiisg<16 ? current : peer_slot;
    device char * peer_out = dst + ulong(peer_slot)*args.ne0*sizeof(float);
"""
        + body[end:]
    )
    body = replace_once(
        body,
        "src1  + i11*args.nb11 + i12*args.nb12;",
        "src1 + (input_slot%8)*args.nb11 + (input_slot/8)*args.nb12;",
    )
    body = replace_once(
        body,
        "kernel_mul_mv_q4_K_f32_lanes<4>(args0,src0_cur,src1_cur,dst_cur,shmem,tgpig,tiisg,lane_row);",
        f"mp_down_halves<{rows}>(args0,src0_cur,src1_cur,dst_cur,shmem,tgpig,tiisg,sgitg,paired,uint(odd),peer_out);",
    )
    if mode.startswith("quad"):
        # Four occurrences can all load the same row. Pick the first
        # pair in group zero and the last pair in group one. A slot's
        # rank selects its quarter of the output. Otherwise use the
        # control layout, including the unpaired last slot of a triple.
        fn = replace_once(fn, "2*half_block + sgitg", "half_block")
        begin = body.index("    // Each SIMD group")
        end = body.index("    const int iid1 =", begin)
        body = (
            body[:begin]
            + """    const bool four = own >= 0 && popcount(bits)==4;
    uint other = current;
    uint rank = uint(odd);
    if (four) {
        rank = popcount(before);
        const uint first = ctz(bits);
        const uint last = 31u-clz(bits);
        tgpig.z = sgitg ? last : first;
        other = sgitg ? 31u-clz(bits ^ (1u<<last)) : ctz(bits ^ (1u<<first));
    } else {
        if (paired && sgitg) tgpig.z = peer_slot;
        other = tgpig.z;
    }
    const uint input_slot = tiisg<16 ? tgpig.z : other;
    device char * peer_out = dst + ulong(other)*args.ne0*sizeof(float);
"""
            + body[end:]
        )
        body = replace_once(
            body,
            "tiisg,sgitg,paired,uint(odd),peer_out);",
            "tiisg,paired ? ushort(odd) : sgitg,four,rank,peer_out);",
        )
    if mode == "plain4":
        body = (
            body[: body.index("    const int own =")]
            + "    const bool paired=false, odd=false;\n    const uint input_slot=current;\n    device char * peer_out=dst;\n"
            + body[body.index("    const int iid1 =") :]
        )
    src[MV] = s[:k] + fn + "\n" + body
    device = replace_once(
        src[DEVICE],
        "ne01 % 16 == 0 && ne11 == 8 && ne12 == 4",
        f"ne01 % {4 * rows} == 0 && ne11 == 8 && ne12 == 4",
    )
    src[DEVICE] = replace_once(
        device,
        'nr0 = 8;\n        suffix = "_down";',
        f'nr0 = {2 * rows};\n        suffix = "_down";',
    )
    return src


def patch_sources(raw, mode):
    from .build_engine import shared_sources

    return apply(shared_sources(raw, "q5four"), mode)


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
