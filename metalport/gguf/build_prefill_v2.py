"""Build the previous grouped backend and the second prefill experiment on b13044."""

from pathlib import Path
from textwrap import indent

from . import build_prefill as first
from .build_moe import HASHES as MOE_HASHES, build_variants, replace_once

DELTA = "kernels/gated_delta_net.metal"
MATMUL = "kernels/mul_mm_tensor.metal"
HASHES = {
    **first.HASHES,
    # The vector stores assume 32-column tiles and the sparse path uses 32 keys.
    "ggml-metal-impl.h": "2a41507dbdadbb0ee686f6eb5fc7a206d35d17838b9569b444ae01d91c10d3b1",
    DELTA: "a4857787d026fef62c740d24d30b2354adf1f13d0b9f6459d8f27b7eac39c2c1",
    MATMUL: MOE_HASHES[MATMUL],
}


def sparse(host, shader):
    # Interleave eight adjacent queries per group of heads. Pad only the
    # dispatch, with a uniform early exit for threadgroups past the last row.
    host = replace_once(
        host,
        "enc, ne01, ne02/nqptg, ne03, 32, nsg, 1);",
        "enc, ne02/nqptg*8, (ne01 + 7)/8, ne03, 32, nsg, 1);",
    )
    size = "const size_t smem_half = (size_t) (dk_pad + 4*ncpsg + 2*dv_pad)*nqptg*nsg;"
    host = replace_once(
        host,
        size,
        """// Grouped sparse queries only share two FP32 scalars and the result per row.
            if (use_sparse && nqptg == 4) {
                return nsg*nqptg*(2 + dv_pad)*sizeof(float);
            }
            """
        + size,
    )
    for old, new in (
        (
            "const ushort iq2 = tgpig[1]*(mp_heads ? Q : 1);",
            "const ushort iq2 = mp_heads ? (tgpig[0]/8)*Q : tgpig[1];",
        ),
        (
            "const ushort iq1 = tgpig[0];",
            """const ushort iq1 = mp_heads ? tgpig[1]*8 + tgpig[0]%8 : tgpig[0];
    if (mp_heads && iq1 >= args.ne01) return;""",
        ),
        ("constexpr short SH  = 4*Q*C;", "const short SH  = mp_heads ? 4*Q : 4*Q*C;"),
        ("const int SMEM_Q = Q*NSG*PK;", "const int SMEM_Q = mp_heads ? 0 : Q*NSG*PK;"),
        ("threadgroup int * spidx = (", "threadgroup int * spidx = !mp_heads && ("),
        (
            "for (short i = tiisg; i < SH/4; i += NW)",
            "for (short i = tiisg; i < (mp_heads ? 0 : SH/4); i += NW)",
        ),
    ):
        shader = replace_once(shader, old, new)
    return host, shader


def recurrent(host, shader):
    # Keep eligibility in sync with the function constants in delta_rows.metal.
    dispatch = "ggml_metal_encoder_dispatch_threadgroups(enc, op->src[2]->ne[0]/nsg, op->src[2]->ne[1], op->src[2]->ne[3], 32, nsg, 1);"
    host = replace_once(
        host,
        dispatch,
        """const int rows = ne20 == 128 && ne22 >= 32 && op->src[3]->ne[0] == 1 &&
            ggml_get_op_params_i32(op, 0) == 1 && op->src[6] == nullptr ? 4 : 1;
    ggml_metal_encoder_dispatch_threadgroups(enc, ne20/(nsg*rows), ne21, ne23, 32, nsg, 1);""",
    )
    start = shader.index("    const uint i20 = tgpig.x*NSG + ty;")
    code = Path(__file__).with_name("delta_rows.metal").read_text()
    return host, shader[:start] + indent(code, "    ") + shader[start:]


def dense(shader):
    # Both block sizes are multiples of the entire 32-column tile. Retain
    # upstream checks for row tails, dynamic K and all other formats.
    start = shader.index(
        "                    FOR_UNROLL (short i = 0; i < 16; i++) {\n                        // Zero-pad A"
    )
    return (
        shader[:start]
        + """                    if (is_same<block_q, block_q8_0>::value || is_same<block_q, block_q5_K>::value) {
                        *(threadgroup SA_4x4 *)(sa + row*N_MM_NK_TOTAL + k_base) = temp_a;
                    } else """
        + shader[start:].lstrip()
    )


def patch_sources(original, mode):
    sources = first.patch_sources(original, "grouped")
    if mode == "grouped":
        return sources
    if mode == "diagnostic":
        # Keep the profile on the prior backend. The dense projections use
        # several formats, so a single MUL_MAT total hides where time goes.
        sources[first.CONTEXT] = replace_once(
            first.instrument(sources[first.CONTEXT]),
            "case GGML_OP_MUL_MAT_ID:\n        case GGML_OP_MUL_MAT:",
            """case GGML_OP_MUL_MAT: return ggml_type_name(node->src[0]->type);
        case GGML_OP_MUL_MAT_ID:
        case GGML_OP_CPY:
        case GGML_OP_GET_ROWS:
        case GGML_OP_RMS_NORM:
        case GGML_OP_MUL:
        case GGML_OP_ADD:
        case GGML_OP_GLU:
        case GGML_OP_CONCAT:
        case GGML_OP_CONT:""",
        )
        return sources
    if mode != "optimized":
        raise ValueError(mode)
    sources[first.HOST], sources[first.VEC] = sparse(
        sources[first.HOST], sources[first.VEC]
    )
    sources[first.HOST], sources[DELTA] = recurrent(sources[first.HOST], sources[DELTA])
    sources[MATMUL] = dense(sources[MATMUL])
    return sources


if __name__ == "__main__":
    build_variants(("grouped", "diagnostic", "optimized"), HASHES, patch_sources)
