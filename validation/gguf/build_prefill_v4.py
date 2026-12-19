"""Build the b13044 MoE control and the dense and sparse attention experiment."""

from pathlib import Path
from textwrap import indent

from . import build_moe_v3 as moe
from .build_moe import build_variants, replace_once
from .build_prefill import CONTEXT, HOST, VEC, instrument
from .build_prefill_v2 import MATMUL

F16 = "kernels/fa_vec_f16.metal"
HASHES = {
    **moe.HASHES,
    F16: "5728911b7af847311df678491591755c1e6abe8a0801dffbe9d2e36c00f2b00b",
    # The vector loop depends on finite entries preceding all -1 padding.
    "kernels/fa_aux.metal": "ee987d08131c55464083c4dc4233c191241f09d277ab1f13435122d44b38f6af",
    "kernels/dequantize.h": "c68ca3b4a8904ffb8a3947614a917d0f395cc52fbde7f99bd8de72e0012cbf99",
}


def sparse(sources):
    # Inherit all V2 checks, including a single mask, 256-wide F16 keys and
    # values, NE=1, no score cap or bias, and a single workgroup per query.
    host = replace_once(
        sources[HOST],
        "nqptg = mp_width;",
        "nqptg = ne01 >= 256 && n_kv_max_sparse >= 1024 && (ne02/ne12) % 8 == 0 ? 8 : mp_width;",
    )
    sources[HOST] = replace_once(
        host,
        "if (use_sparse && nqptg == 4) {",
        """if (use_sparse && nqptg == 8) {
                return nsg*nqptg*(2 + dv_pad)*sizeof(float)/2;
            }
            if (use_sparse && nqptg == 4) {""",
    )
    # Only add the specialization that can be selected by the above guard.
    shader = sources[F16]
    spec = next(
        line for line in shader.splitlines() if "vec_f16_dk256_dv256_q4_ne1" in line
    )
    wide = replace_once(spec, "_q4_ne1", "_q8_ne1")
    wide = replace_once(wide, ", 1, 4>;", ", 1, 8>;")
    sources[F16] = replace_once(shader, spec, spec + "\n" + wide)

    body = Path(__file__).with_name("sparse_heads.metal").read_text()
    old = indent(body, "            ")
    body = replace_once(
        body,
        "    const int row = pidx[block + tiisg];",
        """    const int row = pidx[block + tiisg];
    // The sparse prepass packs all live keys before the padding.
    const int count = simd_sum(int(row >= 0));
    if (count == 0) break;""",
    )
    loop = "    FOR_UNROLL (short col = 0; col < 32; ++col)"
    if body.count(loop) != 2:
        raise ValueError("Expected both score and value loops")
    body = body.replace(
        loop, "    #pragma unroll 8\n    for (short col = 0; col < count; ++col)"
    )
    body = body.replace("if (key >= 0) {", "{")
    merge = Path(__file__).with_name("sparse_merge.metal").read_text()
    pos = body.rindex("\nFOR_UNROLL (short h = 0; h < Q; ++h) {")
    wide_path = (
        "            if (Q == 8) {\n"
        + indent(body[:pos] + "\n" + merge, "                ")
        + "            } else {\n"
    )
    source = replace_once(
        sources[VEC], old, wide_path + indent(old, "    ") + "            }\n"
    )
    # The eight-head variant uses its own compact scratch, so keep the
    # pointer for the original merge inside the allocated range.
    sources[VEC] = replace_once(
        source, "2*sgitg*Q*PV", "2*(mp_heads && Q == 8 ? 0 : sgitg)*Q*PV"
    )


def dense(shader):
    start = shader.index("    // Accumulate partial results over K dimension")
    end = shader.index("    // Store result tile to output matrix", start)
    code = Path(__file__).with_name("projection.metal").read_text()
    return (
        shader[:start]
        + indent(code, "    ")
        + "    else {\n"
        + indent(shader[start:end], "    ")
        + "    }\n\n"
        + shader[end:]
    )


def patch_sources(original, mode):
    sources = moe.patch_sources(original, "moe")
    if mode == "moe":
        return sources
    if mode not in ("projection", "diagnostic"):
        raise ValueError(mode)
    sparse(sources)
    sources[MATMUL] = dense(sources[MATMUL])
    if mode == "diagnostic":
        sources[CONTEXT] = instrument(sources[CONTEXT])
    return sources


if __name__ == "__main__":
    build_variants(("moe", "projection", "diagnostic"), HASHES, patch_sources)
