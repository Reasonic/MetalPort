"""Process short replay windows by channel, including adjacent cache writes."""

from . import build_proof, build_replay_conv
from .build_fusion_v5 import HEADER, SSM, TABLE
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_short_q6 import HASHES

MODES = ("control", "replayFold", "replayFoldAudit")

# Inherit the prompt's graph use-count, dtype, stride and visibility checks.
# Short windows fit in one thread. A same-address reuse is safe only when
# that thread owns the whole input and output of the channel.
SHORT = replace_once(
    build_replay_conv.CHECK, "mp_replay_conv_check", "mp_short_window_check"
)
SHORT = replace_once(SHORT, "out->ne[1] < 64 || out->ne[1] > INT32_MAX",
                     "out->ne[1] < 2 || out->ne[1] > 8")
SHORT = replace_once(
    SHORT, "if (mp_overlaps(x,out) || mp_overlaps(filter,out)) return false;",
    """const bool same_channels = x->data == out->data && x->nb[0] == out->nb[1];
        if ((!same_channels && mp_overlaps(x,out)) || mp_overlaps(filter,out)) return false;""",
)

# ggml's filtered encoder skips the view/transpose. Require the exact two
# views of the same channel-first tensor before merging a cache write.
HISTORY = """
static bool mp_history_window_check(const ggml_metal_fusion * fusion,
        const ggml_tensor * const * nodes, const ggml_cgraph * gf,
        const int * indices, int idx, ggml_metal_fusion_mode mode) {
    if (!mp_short_window_check(fusion, nodes+1, gf, indices, idx+1, mode)) return false;
    const auto * cache = nodes[0];
    const auto * tail = cache->src[0];
    const auto * x = nodes[1]->src[0];
    const auto * filter = nodes[2]->src[1];
    const auto * out = nodes[3];
    if (x->op != GGML_OP_TRANSPOSE || !x->view_src || tail->op != GGML_OP_VIEW ||
        x->src[0] != tail->src[0] || x->view_src != tail->view_src ||
        tail->type != GGML_TYPE_F32 || cache->type != GGML_TYPE_F32 ||
        !ggml_is_matrix(tail) || !ggml_are_same_shape(cache,tail) ||
        !ggml_is_contiguous(cache) || !ggml_is_contiguous(tail) ||
        tail->ne[0] != out->ne[0] || tail->nb[1] != x->nb[0] ||
        (tail->ne[1] != 3 && tail->ne[1] != x->ne[0]) ||
        x->view_offs > tail->view_offs ||
        tail->view_offs - x->view_offs != (x->ne[0]-tail->ne[1])*x->nb[0]) return false;
    if (mode == GGML_METAL_FUSION_FULL &&
        (!cache->data || uintptr_t(cache->data)%4 || mp_overlaps(cache,x) ||
         mp_overlaps(cache,filter) || mp_overlaps(cache,out))) return false;
    return true;
}
"""
PATTERNS = """
    { GGML_METAL_FUSION_MP_REPLAY_FOLD,
      { GGML_OP_CPY, GGML_OP_CONT, GGML_OP_SSM_CONV, GGML_OP_UNARY },
      {0}, true, mp_history_window_check },
    { GGML_METAL_FUSION_MP_REPLAY_FOLD,
      { GGML_OP_CONT, GGML_OP_SSM_CONV, GGML_OP_UNARY },
      {}, true, mp_short_window_check },
"""

ENCODE = """
    if (((op->op == GGML_OP_CPY && ne1 >= 3 && ne1 <= 11) ||
         (op->op == GGML_OP_CONT && ne0 >= 5 && ne0 <= 11)) && ctx->use_fusion()) {
        int n = 1;
        const auto * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_MP_REPLAY_FOLD) {
            const auto * x = ctx->node(idx+n-3)->src[0];
            const auto * filter = ctx->node(idx+n-2)->src[1];
            const auto * out = ctx->node(idx+n-1);
            const char * name = "kernel_mp_replay_fold";
            auto pipeline = ggml_metal_library_get_pipeline(lib, name);
            if (!pipeline.pipeline) pipeline = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
            uint32_t dims[] = {uint32_t(out->ne[0]), uint32_t(out->ne[1]),
                x->data == out->data ? 0u : uint32_t(x->nb[0]/4),
                n == 4 ? uint32_t(op->ne[1]) : 0u};
            ggml_metal_encoder_set_pipeline(enc, pipeline);
            ggml_metal_encoder_set_bytes(enc, dims, sizeof(dims), 0);
            ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(x), 1);
            ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(filter), 2);
            ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(out), 3);
            ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(n == 4 ? op : out), 4);
            ggml_metal_encoder_dispatch_threadgroups(enc, (dims[0]+127)/128, 1, 1, 128, 1, 1);
            ctx->count_fusions(fusion);
            return n;
        }
    }
"""

SHADER = """
kernel void kernel_mp_replay_fold(
        constant uint4 & dims,
        device const uint * src,
        device const float * filter,
        device uint * dst,
        device uint * history,
        uint c [[thread_position_in_grid]]) {
    if (c >= dims.x) return;
    // Stage all source bits before writing anything. Each thread owns one
    // channel across every window, including any allocator-reused storage.
    const device uint * input = dims.z == 0 ? dst : src;
    const uint stride = dims.z == 0 ? dims.x : dims.z;
    uint bits[11];
    for (uint j = 0; j < dims.y+3; ++j)
        bits[j] = input[ulong(j)*stride+c];
    for (uint j = 0; j < dims.w; ++j)
        history[ulong(j)*dims.x+c] = bits[dims.y+3-dims.w+j];
    const float4 w = float4(*(device const packed_float4 *)(filter + 4ul*c));
    for (uint t = 0; t < dims.y; ++t) {
        const float4 window = as_type<float4>(uint4(bits[t], bits[t+1], bits[t+2], bits[t+3]));
        float sumf = 0.0f;
        sumf += dot(window, w);
        dst[ulong(t)*dims.x+c] = as_type<uint>(sumf/(1.0f + exp(-sumf)));
    }
}
"""


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = build_proof.patch_sources(raw, "control")
    if mode == "control":
        return src
    anchor = "    GGML_METAL_FUSION_MP_REPLAY_CONV,"
    src[HEADER] = replace_once(src[HEADER], anchor, anchor + "\n    GGML_METAL_FUSION_MP_REPLAY_FOLD,")
    anchor = "static const std::vector<ggml_metal_fusion> ggml_metal_fusions = {"
    src[TABLE] = replace_once(src[TABLE], anchor, SHORT + HISTORY + anchor + PATTERNS)
    host = src[HOST]
    at = host.index("    if (op->op == GGML_OP_CONT && ctx->use_fusion())", host.index("int ggml_metal_op_cpy("))
    encode = ENCODE
    if mode == "replayFoldAudit":
        marker = "            ctx->count_fusions(fusion);"
        encode = replace_once(encode, marker,
            r'            std::fprintf(stderr, "MPTRACE REPLAYFOLD %u %u %u\n",dims[0],dims[1],dims[3]);'
            + "\n" + marker)
    src[HOST] = host[:at] + encode + host[at:]
    src[SSM] += SHADER
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
