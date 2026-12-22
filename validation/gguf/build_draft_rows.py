"""Probe bounded draft-head vocabulary projections in b13044's greedy MTP verifier."""

from .build_decode_rows import HASHES, MV
from .build_exact_verify import patch_sources as exact
from .build_moe import build_variants, replace_once
from .build_prefill import HOST

HEADER = "ggml-metal-impl.h"

# A complete group of scalar Q6_K rows uses two SIMD groups of 32 lanes.
# After the last requested weight block, each lane masks one unused id.
MASK = """
    if (args.mp_draft_rows > 0) {
        const uint groups = uint(args.mp_draft_rows)/(N_R0_Q6_K*FC_mul_mv_nsg);
        if (tgpig.x >= groups) {
            const uint id = uint(args.mp_draft_rows) +
                ((tgpig.x-groups)*FC_mul_mv_nsg + sgitg)*32 + tiisg;
            if (id < uint(args.ne0)) ((device float *)dst)[id] = -INFINITY;
            return;
        }
    }
"""

# Restrict this experiment to a separate, single-step b13044 next-token
# prediction graph. No shape alone may identify a draft output.
DETECT = """
        const char * requested = std::getenv("MP_DRAFT_ROWS");
        if (requested && mp_verify_width == 0) {
            int limit = 0;
            for (int rows : {16384, 32768, 65536, 131072}) {
                if (std::to_string(rows) == requested) limit = rows;
            }
            if (limit) {
                bool input = false, projection = false;
                for (int i = 0; i < gf->n_nodes; ++i) {
                    const char * name = gf->nodes[i]->name;
                    input |= std::strncmp(name, "mtp_hnorm-", 10) == 0;
                    projection |= std::strncmp(name, "mtp_eh_proj-", 12) == 0;
                }
                if (input && projection) mp_draft_rows = limit;
            }
        }
"""

SELECT = """
    if (ctx->mp_draft_rows && ne11 == 1 && ne12 == 1 && ne13 == 1 &&
        ne01 > ctx->mp_draft_rows && ne0 == ne01 && nr1 == 1 &&
        nr0 == N_R0_Q6_K && nsg == N_SG_Q6_K && ctx->mp_draft_rows % (nr0*nsg) == 0 &&
        op->src[0]->type == GGML_TYPE_Q6_K && op->src[1]->type == GGML_TYPE_F32 &&
        op->type == GGML_TYPE_F32 && ggml_is_contiguous(op) &&
        std::strcmp(op->name, "result_output") == 0 &&
        std::strcmp(op->src[0]->name, "output.weight") == 0) {
        args.mp_draft_rows = ctx->mp_draft_rows;
        if (std::getenv("MP_TRACE_VERIFY")) {
            std::fprintf(stderr, "MP_DRAFT_HEAD %d %d\\n", args.mp_draft_rows, ne01);
        }
    }

"""


def patch_sources(raw, mode):
    if mode != "draft":
        raise ValueError(mode)
    src = exact(raw, "q8pair")
    src[HEADER] = replace_once(
        src[HEADER],
        "} ggml_metal_kargs_mul_mv;",
        "    int32_t mp_draft_rows;\n} ggml_metal_kargs_mul_mv;",
    )
    anchor = (
        "    kernel_mul_mv_q6_K_f32_impl<N_R0_Q6_K, constant ggml_metal_kargs_mul_mv &>"
    )
    src[MV] = replace_once(src[MV], anchor, MASK + anchor)
    host = replace_once(
        src[HOST], "#include <cstring>", "#include <cstring>\n#include <string>"
    )
    host = replace_once(
        host,
        "    int mp_verify_width = 0;",
        "    int mp_verify_width = 0;\n    int mp_draft_rows = 0;",
    )
    anchor = "        idxs.reserve(gf->n_nodes);"
    host = replace_once(host, anchor, DETECT + anchor)
    begin = host.index("    ggml_metal_kargs_mul_mv args = {")
    end = host.index("    ggml_metal_encoder_set_pipeline", begin)
    host = (
        host[:begin]
        + replace_once(
            host[begin:end], "    };", "        /*.mp_draft_rows =*/ 0,\n    };"
        )
        + SELECT
        + host[end:]
    )
    anchor = "        ggml_metal_encoder_dispatch_threadgroups(enc, ((ne01 + nr0*nsg - 1)/(nr0*nsg)), ((ne11 + nr1 - 1)/nr1), ne12*ne13, 32, nsg, 1);"
    a = host.index(anchor, begin)
    src[HOST] = (
        host[:a]
        + """        const int limit = args.mp_draft_rows;
        const int groups = limit ? limit/(nr0*nsg) + (ne01-limit+32*nsg-1)/(32*nsg)
                                 : (ne01 + nr0*nsg - 1)/(nr0*nsg);
        ggml_metal_encoder_dispatch_threadgroups(enc, groups, ((ne11 + nr1 - 1)/nr1), ne12*ne13, 32, nsg, 1);"""
        + host[a + len(anchor) :]
    )
    return src


if __name__ == "__main__":
    build_variants(("draft",), HASHES, patch_sources)
