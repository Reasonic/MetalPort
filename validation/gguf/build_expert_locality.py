"""Schedule compact IQ4_XS gate/up panels by expert on the frozen control."""

from . import build_proof
from .build_moe import build_variants, replace_once
from .build_prefill_v2 import MATMUL
from .build_short_q6 import HASHES

MODES = ("control", "expertLocality")
KERNEL = "kernel void kernel_mp_compact_glu("

ORIGINAL = """    if (tgpig.x >= routes[0]) return;
    const device uint * descriptor = routes + 1 + 3*tgpig.x;"""

# The map writes consecutive descriptors for each expert. Number only live
# groups, ignoring the host grid's padding. Each run of R descriptors owns a
# contiguous interval of R*panels ordinals. Transpose *within* that interval
# so the next group reuses the same pair of weight panels on different rows.
# Partition by 64-descriptor pages to bound lookups even for one hot expert.
# The page boundaries split runs deterministically, never per threadgroup.
LOCALITY = """    const uint live = routes[0];
    if (tgpig.x >= live) return;
    uint route_tile = tgpig.x;
    uint out_tile = tgpig.y;
    const uint panels = uint(args.ne0)/32u;
    if (args.tile_width == 64 && args.ne02 > 1 && args.ne00 >= 512 &&
        args.ne00%256 == 0 && args.ne0 >= 64 && args.ne0%32 == 0 &&
        live > 1u && live <= 0xffffffffu/3u && ulong(live)*panels <= 0xffffffffu) {
        const uint ordinal = tgpig.y*live + tgpig.x;
        const uint pivot = ordinal/panels;
        const uint page = pivot & ~63u;
        const uint limit = min(live, page+64u);
        const uint owner = routes[1u + 3u*pivot];
        uint lo = pivot;
        uint hi = pivot+1u;
        while (lo > page && routes[1u + 3u*(lo-1u)] == owner) --lo;
        while (hi < limit && routes[1u + 3u*hi] == owner) ++hi;
        const uint local_id = ordinal - lo*panels;
        const uint span = hi-lo;
        route_tile = lo + local_id%span;
        out_tile = local_id/span;
    }
    const device uint * descriptor = routes + 1 + 3*route_tile;"""


def transform(shader):
    if shader.count(KERNEL) != 1:
        raise ValueError("Expected one compact gate/up kernel")
    start = shader.index(KERNEL)
    end = shader.index("\n}", start)
    body = shader[start:end]
    if body.count("tgpig.") != 3:
        raise ValueError("Unexpected compact gate/up grid")
    body = replace_once(body, ORIGINAL, LOCALITY)
    body = replace_once(
        body, "const int first = tgpig.y*32;", "const int first = out_tile*32;"
    )
    return shader[:start] + body + shader[end:]


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = build_proof.patch_sources(raw, "control")
    if mode == "expertLocality":
        src[MATMUL] = transform(src[MATMUL])
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
