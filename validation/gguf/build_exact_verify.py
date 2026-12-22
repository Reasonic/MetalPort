"""Use direct-style dense projections only for graphs scoring multiple logits."""

from .build_shared_mv import Q8_MODES, patch_sources as shared
from .build_moe import build_variants, replace_once
from .build_decode_rows import HASHES
from .build_prefill import HOST


def patch_sources(raw, mode):
    if mode not in Q8_MODES:
        raise ValueError("Unverified schedule")
    src = shared(raw, mode)
    host = src[HOST]
    # Remove the isolated test binary's hook. Select per graph, including when
    # its nodes are encoded in independent command buffers on several threads.
    a = host.index("// Test binary only. The caller")
    b = host.index("static int ggml_metal_op_mul_mat_impl", a)
    host = host[:a] + host[b:]
    host = replace_once(
        host,
        "struct ggml_metal_op {",
        """#include <cstring>
#include <cstdlib>
#include <cstdio>

struct ggml_metal_op {
    int mp_verify_width = 0;
""",
    )
    host = replace_once(
        host,
        "        idxs.reserve(gf->n_nodes);",
        """        // Ordinary prefill returns one logit vector even on a short
        // checkpoint tail. Only change a graph with multiple target outputs.
        for (int i = gf->n_nodes - 1; i >= 0; --i) {
            const auto * output = gf->nodes[i];
            if (!(output->flags & GGML_TENSOR_FLAG_OUTPUT)) continue;
            if (std::strcmp(output->name, "result_output") != 0) continue;
            if (output->ne[1] >= 2 && output->ne[1] <= 8 &&
                output->ne[2] == 1 && output->ne[3] == 1) {
                mp_verify_width = int(output->ne[1]);
                if (idx_start == 0 && std::getenv("MP_TRACE_VERIFY")) {
                    std::fprintf(stderr, "MP_VERIFY_WIDTH %d\\n", mp_verify_width);
                }
            }
            break;
        }
        idxs.reserve(gf->n_nodes);""",
    )
    host = replace_once(
        host,
        "    if (mp_direct_mask && op->src[1]->type == GGML_TYPE_F32 &&",
        """    constexpr int mp_direct_mask = 31;
    if (ctx->mp_verify_width && op->src[1]->ne[1] == ctx->mp_verify_width &&
        op->src[1]->type == GGML_TYPE_F32 &&""",
    )
    src[HOST] = host
    return src


if __name__ == "__main__":
    build_variants(Q8_MODES, HASHES, patch_sources)
