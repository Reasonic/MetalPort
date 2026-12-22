"""Build the b13044 dense tile control and packed sparse attention backend."""

from pathlib import Path
from textwrap import indent

from . import build_tiles_v8 as previous
from .build_moe import build_variants, replace_once
from .build_prefill import HOST, VEC

HASHES = previous.HASHES
HEADER = "ggml-metal-impl.h"
AUX = "kernels/fa_aux.metal"


def dispatch(host):
    # Choose the final head count (including the memory fallback) before
    # encoding the index pass. Both kernels must agree on the entry format.
    start = host.index("        // vec kernel\n        // sparse:")
    before = host.index("        if (use_sparse) {", start)
    choose = host.index("        // note: for simplicity assume the K", before)
    end = host.index("        const int32_t ns10 = nb11_attn/nb10_attn;", choose)
    plan = replace_once(
        host[choose:end],
        "return nsg*nqptg*(2 + dv_pad)*sizeof(float)/2;",
        "return nsg*4*(2 + dv_pad)*sizeof(float)/2;",
    )
    guard = """        const bool mp_packed = use_sparse && nqptg == 8 &&
                ne30 > 0 && ne30 <= 65535 &&
                nb11_attn <= UINT32_MAX/ne30 && nb21_attn <= UINT32_MAX/ne30;

"""
    host = host[:before] + plan + guard + host[before:choose] + host[end:]
    for spaces in (3, 1):
        key = "/*.n_kv_max_padded" + " " * spaces + "=*/ n_kv_max_padded,"
        host = replace_once(
            host, key, key + "\n" + " " * (10 + 2 * spaces) + "mp_packed,"
        )
    return host


def packed_index(aux):
    # This covers register-resident positions and the overflow rescan.
    for target in ("local[nloc]", "pidx[base + j2]"):
        aux = replace_once(
            aux,
            f"{target} = i;",
            f"{target} = args.mp_packed ? as_type<int>(uint(i) | (uint(as_type<ushort>(pm[i])) << 16)) : i;",
        )
    return aux


def attention(shader):
    start = shader.index("                // One sparse mask row")
    end = shader.index("                if (sgitg == 0) {", start)
    body = shader[start:end]
    a = body.index("                    const int row = pidx")
    b = body.index("                    float score[Q]", a)
    c = body.index("                // Half of the SIMD groups", b)
    packed = Path(__file__).with_name("sparse_packed.metal").read_text()
    exchange = Path(__file__).with_name("sparse_exchange.metal").read_text()
    loops = body[b:c].replace("#pragma unroll 8", "#pragma unroll 4")
    for var, stride in (("k", "nb11"), ("v", "nb21")):
        loops = replace_once(
            loops,
            f"""const int key = simd_shuffle(row, col);
                        {{
                            device const half4 * src = (device const half4 *)({var} + key*args.{stride}) + tiisg;""",
            f"""const uint pos = simd_shuffle({var}pos, col);
                        {{
                            const ulong off = args.mp_packed ? ulong(pos) : pos*args.{stride};
                            device const half4 * src = (device const half4 *)({var} + off) + tiisg;""",
        )
    body = body[:a] + indent(packed, " " * 20) + loops + indent(exchange, " " * 16)
    shader = shader[:start] + body + shader[end:]
    # The eight-head path initializes results in registers. Shared memory
    # is first used by the senders in the exchange, with its own barrier.
    shader = replace_once(
        shader,
        "if ((DV4/NL % NW == 0) || tiisg < NL) {",
        "if (!(mp_heads && Q == 8) && ((DV4/NL % NW == 0) || tiisg < NL)) {",
    )
    sync = (
        "threadgroup_barrier(mem_flags::mem_threadgroup);\n\n    {\n        float S[Q];"
    )
    return replace_once(shader, sync, "if (!(mp_heads && Q == 8)) " + sync)


def patch_sources(raw, mode):
    if mode not in ("tiles", "packed", "diagnostic"):
        raise ValueError(mode)
    sources = previous.patch_sources(
        raw, "diagnostic" if mode == "diagnostic" else "tiles"
    )
    if mode == "tiles":
        return sources
    for suffix in ("_idx", ""):
        end = "} ggml_metal_kargs_flash_attn_ext_vec" + suffix + ";"
        sources[HEADER] = replace_once(
            sources[HEADER], end, "    int32_t  mp_packed;\n" + end
        )
    sources[HOST] = dispatch(sources[HOST])
    sources[AUX] = packed_index(sources[AUX])
    sources[VEC] = attention(sources[VEC])
    if mode == "diagnostic":
        anchor = "        ggml_metal_kargs_flash_attn_ext_vec args = {"
        sources[HOST] = replace_once(
            sources[HOST],
            anchor,
            r'        if (mp_packed) fprintf(stderr, "MPATTN %d %d %d\n", int(ne01), int(ne30), n_kv_max_sparse);'
            + "\n"
            + anchor,
        )
    return sources


if __name__ == "__main__":
    build_variants(("tiles", "packed", "diagnostic"), HASHES, patch_sources)
