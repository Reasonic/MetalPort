"""Share a Q5_K panel across more token columns with four readers per row."""

from .build_q5_tiles import apply as tile
from .build_moe import build_variants
from .build_prefill import HOST
from .build_prefill_v2 import MATMUL
from .build_short_q6 import HASHES

MODES = ("control", "fan128", "fan256", "fanpad", "fanstripe", "fanbank")


def apply(src, mode):
    if mode not in MODES:
        raise ValueError(mode)
    if mode == "control":
        return src
    tile(src, "pitch128" if mode == "fanpad" else "edge128")
    n = 128 if mode == "fan128" else 256
    host = src[HOST]
    i = host.index("        if (paired && ne00>=1024")
    j = host.index("        const size_t smem = paired ?", i)
    h = (
        host[i:j]
        .replace("*128*sizeof", "*64*sizeof")
        .replace("(ne01+127)/128", "(ne01+63)/64")
        .replace("(ne11+128-1)/128", f"(ne11+{n}-1)/{n}")
    )
    if mode == "fanbank":
        h = h.replace("*64*sizeof", "*128*sizeof")
    src[HOST] = host[:i] + h + host[j:]
    shader = src[MATMUL]
    i = shader.index("    // Normal b13044 launches")
    j = shader.index("    // Two adjacent Q5_K groups", i)
    body = (
        shader[i:j]
        .replace("128 rows.", "64 rows.")
        .replace("rows=128, tokens=128", f"rows=64, tokens={n}")
    )
    body = body.replace("tiitg/2", "tiitg/4").replace("tiitg%2)*16", "tiitg%4)*8")
    body = body.replace("SA_4x4 tiles[2];", "vec<SA, 4> tiles[2][2];").replace(
        "v < 4", "v < 2"
    )
    a = body.index("                threadgroup_barrier(")
    b = body.index("                auto inputs=", a)
    bank = mode == "fanbank"
    body = (
        body[:a]
        + f"""
                threadgroup SA * panel=(threadgroup SA *)sa+{("(part64 & 1)*rows*pitch" if bank else "0")};
                {"" if bank else "threadgroup_barrier(mem_flags::mem_threadgroup);"}
                FOR_UNROLL (short v=0; v<2; ++v) {{
                    *(threadgroup vec<SA, 4> *)(panel+pos+4*v)=tiles[0][v];
                    *(threadgroup vec<SA, 4> *)(panel+pos+32+4*v)=tiles[1][v];
                }}
                threadgroup_barrier(mem_flags::mem_threadgroup);
                auto weights=tensor(panel,dextents<int,2>(64,rows),array<int,2>({{1,pitch}}));
"""
        + body[b:]
    )
    if mode == "fanstripe":
        body = body.replace("tiitg/4", "tiitg%64").replace("tiitg%4", "tiitg/64")
    if "@UNPACK@" in body or "tiitg%2" in body or "SA_4x4" in body:
        raise ValueError("Incompatible lane layout")
    src[MATMUL] = shader[:i] + body + shader[j:]
    return src


def patch_sources(raw, mode):
    from .build_engine import shared_sources

    return apply(shared_sources(raw, "q5four"), mode)


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
