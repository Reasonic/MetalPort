"""Qwen4: command buffers end where no group of steps is cut, right behind the sum that ends the attention or the experts of a layer.

The engine sends a graph in blocks of about 256 steps. Many kernels here replace a group of steps, and a group that lies in two blocks
falls back to single steps. Counted on an M5: 28 more steps in a check of 4 rows, 35 in one of 8, and with prompts 7 of 30 delta nets
without their 16-bit step. The first block stays as it is: it is short so that the chip starts early.
Graphs without these sums (other models) are sent as before.
"""
from metalport.gguf.build_moe import replace_once
from .build_prefill import HOST

CONTEXT = HOST.replace("ops.cpp", "context.m")
COMPUTE = "enum ggml_status ggml_metal_graph_compute(ggml_metal_t ctx, struct ggml_cgraph * gf) {\n"
CUT = "                i1 = MIN(i1, gf->n_nodes);\n"
CODE = """// The first place from i1 on where no group is cut.
static int mp_block_end(struct ggml_cgraph * gf, int i1) {
    for (int i = i1; i < MIN(i1 + 256, gf->n_nodes); ++i) {
        if (strncmp(gf->nodes[i - 1]->name, "hc_combine-", 11)) continue;
        while (i1 < i) i1 += ggml_metal_fusion_max(gf, i1);
        return i1;
    }
    return i1;
}
"""


def apply(src):
    c = replace_once(src[CONTEXT], COMPUTE, CODE + COMPUTE)
    return {**src, CONTEXT: replace_once(c, CUT, "                if (i0 > 0) i1 = mp_block_end(gf, i1);\n" + CUT)}
