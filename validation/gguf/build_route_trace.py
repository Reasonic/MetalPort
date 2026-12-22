"""Record repeated expert selections in sampled multi-token verification graphs."""

from .build_verify_selected import HASHES, patch_sources as verified
from .build_prefill import CONTEXT
from .build_moe import build_variants, replace_once

SELECT = """
            static int block = 0;
            int sample = 0;
            for (int j = gf->n_nodes-1; j >= 0; --j) {
                const struct ggml_tensor * t = gf->nodes[j];
                if ((t->flags & GGML_TENSOR_FLAG_OUTPUT) && !strcmp(t->name,"result_output")) {
                    if (t->ne[1] == 4 && (++block % 5) == 1) sample = block;
                    break;
                }
            }
"""

# End the sampled chunk immediately after an unfused down projection.
# The selectors are still live there. Copy before the next chunk reuses storage.
SPLIT = """
                const struct ggml_tensor * route = NULL;
                while (i1 < MIN(i0 + n_nodes_chunk, gf->n_nodes)) {
                    const struct ggml_tensor * t = gf->nodes[i1];
                    const int span = ggml_metal_fusion_max(gf, i1);
                    i1 += span;
                    if (sample && span == 1 && t->op == GGML_OP_MUL_MAT_ID &&
                        t->src[0]->type == GGML_TYPE_Q4_K && t->src[1]->ne[1] == 8 &&
                        t->src[2]->type == GGML_TYPE_I32 && t->src[2]->ne[0] == 8 &&
                        t->src[2]->ne[1] == 4 && t->src[2]->nb[0] == 4) {
                        route = t->src[2];
                        break;
                    }
                }
"""

CAPTURE = r"""
                if (route) {
                    struct ggml_metal_buffer_id bid = ggml_metal_get_buffer_id(route);
                    id<MTLBuffer> snapshot = [ggml_metal_device_get_obj(ctx->dev)
                        newBufferWithLength:128 options:MTLResourceStorageModeShared];
                    GGML_ASSERT(snapshot && bid.metal);
                    id<MTLBlitCommandEncoder> blit = [cmd_buf blitCommandEncoder];
                    for (int r = 0; r < 4; ++r)
                        [blit copyFromBuffer:bid.metal sourceOffset:bid.offs+r*route->nb[1]
                             toBuffer:snapshot destinationOffset:r*32 size:32];
                    [blit endEncoding];
                    const int graph = sample, end = i1;
                    [cmd_buf addCompletedHandler:^(id<MTLCommandBuffer> done) {
                        if (done.status != MTLCommandBufferStatusCompleted) return;
                        const int32_t * ids = (const int32_t *)snapshot.contents;
                        char line[512];
                        int n = snprintf(line, sizeof(line), "MP_ROUTES %d %d", graph, end);
                        for (int r = 0; r < 32; ++r) n += snprintf(line+n, sizeof(line)-n, " %d", ids[r]);
                        fprintf(stderr, "%s\n", line);
                    }];
                    [snapshot release];
                }
"""


def patch_sources(raw, mode):
    if mode != "routes":
        raise ValueError(mode)
    src = verified(raw, "verified")
    anchor = "            const int n_nodes_chunk = 256;"
    s = replace_once(src[CONTEXT], anchor, anchor + SELECT)
    s = replace_once(
        s,
        """                while (i1 < MIN(i0 + n_nodes_chunk, gf->n_nodes)) {
                    i1 += ggml_metal_fusion_max(gf, i1);
                }""",
        SPLIT,
    )
    commit = (
        "                [cmd_buf commit];\n\n                // checked and released"
    )
    src[CONTEXT] = replace_once(s, commit, CAPTURE + commit)
    return src


if __name__ == "__main__":
    build_variants(("routes",), HASHES, patch_sources)
