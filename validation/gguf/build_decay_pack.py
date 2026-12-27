"""Compute recurrent decay once per token and head in the dead snapshot tail."""

from . import build_proof
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_prefill_v2 import DELTA
from .build_short_q6 import HASHES

MODES = ("control", "decayPack")
ARGS = "ggml-metal-impl.h"

CHECK = """
// Only entered after the existing GDN_CACHE fusion selected an external
// snapshot destination. Require the exact two private result views.
static uint32_t mp_decay_pairs(const ggml_cgraph * graph, int raw, const ggml_tensor * copy) {
    const auto * op = graph->nodes[raw];
    const auto * v = op->src[2];
    const auto * g = op->src[3];
    const auto * b = op->src[4];
    const auto * tail = copy->src[0];
    const int64_t heads = v->ne[1], steps = v->ne[2];
    if (v->ne[0] != 128 || steps < 1024 || steps > 8192 || v->ne[3] != 1 ||
        heads < 1 || heads > INT32_MAX/(128*(steps+128)) ||
        ggml_get_op_params_i32(op,0) != 1 || op->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(op) || !op->data || uintptr_t(op->data)%8 ||
        op->flags & GGML_TENSOR_FLAG_OUTPUT || op->view_src ||
        !ggml_are_same_shape(g,b) || g->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(g) || !ggml_is_contiguous(b) || g->ne[0] != 1 ||
        g->ne[1] != heads || g->ne[2] != steps || g->ne[3] != 1 ||
        ggml_node_get_use_count(graph,raw) != 2) return 0;
    const size_t pairs = heads*steps;
    const size_t bytes = 128*pairs*sizeof(float);
    if (tail->view_src != op || tail->view_offs != bytes ||
        tail->flags & GGML_TENSOR_FLAG_OUTPUT ||
        ggml_nbytes(op) < bytes+2*pairs*sizeof(float)) return 0;
    bool history = false, scores = false;
    for (int i=raw+1; i<graph->n_nodes && !(history && scores); ++i) {
        const auto * t = graph->nodes[i];
        if (t->src[0] != op) continue;
        if (t == tail && ggml_node_get_use_count(graph,i) == 1) history = true;
        else if (t->view_src == op && t->view_offs == 0 && ggml_nbytes(t) <= bytes) scores = true;
        else return 0;
    }
    if (!history || !scores) return 0;
    const uintptr_t start = uintptr_t(op->data)+bytes;
    auto conflicts = [&](const ggml_tensor * t) {
        if (!t->data || uintptr_t(t->data)%4) return true;
        const uintptr_t p = uintptr_t(t->data);
        return p < start+2*pairs*sizeof(float) && start < p+ggml_nbytes(t);
    };
    for (const auto * t : op->src) if (t && conflicts(t)) return 0;
    if (conflicts(copy->src[1])) return 0;
    return uint32_t(pairs);
}
"""

ENCODE = r"""
    if (n_fuse == 2 && nb_out && ne22 >= 1024) {
        uint32_t pairs = ctx->decay_pairs(idx);
        if (pairs) {
            const char * name = "kernel_mp_decay_pack";
            auto prep = ggml_metal_library_get_pipeline(lib, name);
            if (!prep.pipeline) prep = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
            if (prep.pipeline) {
                auto scratch = ggml_metal_get_buffer_id(op);
                scratch.offs += size_t(pairs)*128*sizeof(float);
                ggml_metal_encoder_set_pipeline(enc, prep);
                ggml_metal_encoder_set_bytes(enc, &pairs, sizeof(pairs), 0);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[3]), 1);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[4]), 2);
                ggml_metal_encoder_set_buffer(enc, scratch, 3);
                ggml_metal_encoder_dispatch_threadgroups(enc, (pairs+127)/128, 1, 1, 128, 1, 1);
                ggml_metal_encoder_memory_barrier(enc);
                args.mp_pairs = pairs;
                if (std::getenv("MP_TRACE_COPY"))
                    std::fprintf(stderr, "MP_DECAY_PACK %u %u\n", uint32_t(ne21), uint32_t(ne22));
            }
        }
    }
"""

PACK = """
kernel void kernel_mp_decay_pack(
        constant uint & pairs,
        device const float * gate,
        device const float * beta,
        device float2 * dest,
        uint i [[thread_position_in_grid]]) {
    if (i < pairs) dest[i] = float2(exp(gate[i]), beta[i]);
}
"""

LOOP = """
        if (args.mp_pairs) {
        device const float2 * packed_gates = (device const float2 *)(
                (device const float *)dst + ulong(args.mp_pairs)*128ul);
        float2 pair = packed_gates[base];
        for (int t=0;t<args.ne22;++t) {
            const float decay = pair.x;
            const float beta = pair.y;
            if (t+1 < args.ne22) pair = packed_gates[base+(t+1)*args.ne21];
"""


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = build_proof.patch_sources(raw, "control")
    if mode == "control":
        return src
    end = "} ggml_metal_kargs_gated_delta_net;"
    src[ARGS] = replace_once(src[ARGS], end, "    int32_t mp_pairs;\n" + end)
    anchor = "struct ggml_metal_op {"
    host = replace_once(src[HOST], anchor, CHECK + anchor + """
    uint32_t decay_pairs(int idx) const {
        return mp_decay_pairs(gf, idxs[idx], node(idx+1));
    }
""")
    fn = host.index("int ggml_metal_op_gated_delta_net(")
    dispatch = host.index("    ggml_metal_encoder_set_pipeline(enc, pipeline);", fn)
    args = replace_once(host[fn:dispatch], "    };\n\n", "        0, // mp_pairs\n    };\n\n")
    src[HOST] = host[:fn] + args + ENCODE + host[dispatch:]
    shader = src[DELTA]
    begin = shader.index("        if (args.ne22 >= 1024) {")
    body = shader.index("            const float4 kt =", begin)
    end = shader.index("        } else {\n        for (int t = 0; t < args.ne22;", body)
    # Keep identical state arithmetic, lane reductions, stores and replay.
    src[DELTA] = shader[:begin] + LOOP + shader[body:end] + "        } else " + shader[begin:].lstrip() + PACK
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
