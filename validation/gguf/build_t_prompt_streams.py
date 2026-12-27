"""Optional, NOT bit-exact: normalized residual streams are kept in half precision.

Every stream mix writes a normalized copy of four residual streams, 64 MB for 2,048 tokens,
and reads it twice. Those steps wait for memory, not arithmetic. The copy has values near 1
and is only an input, so half precision suits it. The residual itself stays FP32.
halfStreams: the update writes halves, the Q8_0 projection and the Q6_K gate read them.
It applies only if exactly those two kernels read the copy. All else keeps FP32.
"""
from . import build_t_prompt_exact as exact
from . import build_t_prompt_stage as stage
from .build_fusion_v5 import NORM
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_prefill_v2 import MATMUL

HASHES = exact.HASHES
PARTS = ("halfStreams",)
MODES = ("halfStreams", "halfStreamsAudit")

MEMBERS = r"""    std::vector<const ggml_tensor *> mp_half;     // stream copies stored as halves
    // Kernels that read node i, also through reshapes and views. Views too far away count as readers.
    int mp_readers(int i) const {
        int n = 0;
        for (int j = idxs[i]; j < std::min(gf->n_nodes, idxs[i] + 160); ++j) {
            const auto * t = gf->nodes[j];
            if (t == node(i) || t->view_src == node(i)) n += ggml_node_get_use_count(gf, j) - (t != node(i));
        }
        return n;
    }
"""
PLAN = r"""
static const ggml_tensor * mp_root(const ggml_tensor * t) { return t && t->view_src ? t->view_src : t; }
// The copy may shrink to halves only if its two readers are the kernels below, in the same encoder.
static bool mp_half_plan(ggml_metal_op_t ctx, int idx) {
    const auto * copy = ctx->node(idx + 2);
    if (copy->view_src || copy->ne[0] % 512 || copy->ne[1] != 4 || copy->ne[2] < 1024 || copy->ne[2] % 64 || copy->ne[3] != 1 || !ggml_is_contiguous(copy)) return false;
    int readers = 0;
    bool down = false, gate = false;
    if (ctx->mp_readers(idx + 2) != 2) return false;
    for (int j = idx + 3; j < std::min(ctx->n_nodes(), idx + 80) && readers < 2; ++j) {
        const auto * t = ctx->node(j);
        if (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE) continue;
        for (int s = 0; s < GGML_MAX_SRC; ++s) {
            if (!t->src[s] || mp_root(t->src[s]) != copy) continue;
            ++readers;
            if (t->src[s]->view_offs || !ggml_is_contiguous(t->src[s])) return false;
            if (t->op == GGML_OP_MUL_MAT && s == 1 && mp_slim_fits(t) && uintptr_t(t->src[0]->data)%2 == 0 && t->buffer &&
                ggml_backend_buft_get_alloc_size(ggml_backend_buffer_get_type(t->buffer), t) >= ggml_nbytes(t) + mp_slim_bytes(t)) down = true;
            else if (t->op == GGML_OP_DSV4_HC_PRE && s == 0 && t->ne[0]*4 == copy->ne[0]*copy->ne[1]) {
                int n = 1;
                const auto * fusion = ctx->can_fuse(j - 1, GGML_METAL_FUSION_FULL, &n);
                gate = fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_MP_GATE;
            }
        }
    }
    if (readers != 2 || !down || !gate || !ggml_metal_device_get_props(ctx->dev)->has_tensor) return false;
    for (const char * name : {"kernel_mp_residual_half", "kernel_mp_slim_tile_half", "kernel_mp_slim_tail_half", "kernel_mp_gated_projection_half", "kernel_mp_slim_expand"}) {
        auto p = ggml_metal_library_get_pipeline(ctx->lib, name);
        if (!p.pipeline) p = ggml_metal_library_compile_pipeline(ctx->lib, name, name, nullptr);
        if (!p.pipeline) return false;
    }
    if (copy->ne[0]/4 > ggml_metal_pipeline_max_theads_per_threadgroup(ggml_metal_library_get_pipeline(ctx->lib, "kernel_mp_residual_half"))) return false;
    ctx->mp_half.push_back(copy);
    @TRACE@
    return true;
}
"""


def clone(text, name, new, swaps):
    """One kernel again under another name, with some types replaced."""
    start = text.index("kernel void " + name + "(")
    if text[:start].endswith("bool STAGED>\n"):   # keep the template line
        start = text.rindex("template<", 0, start)
    body = text[start:text.index("\n}\n", start) + 3]
    for a, b in ((name + "(", new + "("), *swaps):
        body = replace_once(body, a, b)
    return "\n" + body


def apply(src, parts, audit):
    if not parts:
        return src
    host = src[HOST]
    host = replace_once(host, "    std::vector<const ggml_tensor *> mp_late; ", MEMBERS + "    std::vector<const ggml_tensor *> mp_late; ")
    mark = "static int mp_residual_norm(ggml_metal_op_t ctx, int idx, const ggml_metal_fusion * fusion) {"
    host = replace_once(host, mark, "static bool mp_half_plan(ggml_metal_op_t ctx, int idx);\n" + mark)
    mark = "    ggml_metal_encoder_dispatch_threadgroups(enc, ggml_nrows(update), 1, 1, width, 1, 1);"
    host = replace_once(host, mark, '    if (streams == 4 && mp_half_plan(ctx, idx)) ggml_metal_encoder_set_pipeline(enc, ggml_metal_library_get_pipeline(ctx->lib, "kernel_mp_residual_half"));\n' + mark)
    mark = "static bool mp_slim_encode(ggml_metal_op_t ctx, const ggml_tensor * op) {"
    trace = r'std::fprintf(stderr, "MPTRACE HALFSTREAMS %d %d\n", int(copy->ne[0]), int(copy->ne[2]));' if audit else ""
    host = replace_once(host, mark, PLAN.replace("@TRACE@", trace) + mark)
    host = replace_once(host, '    auto tile = get(staged ? "kernel_mp_slim_tile_staged" : "kernel_mp_slim_tile");\n    auto tail = get(staged ? "kernel_mp_slim_tail_staged" : "kernel_mp_slim_tail");',
                        '    const bool halves = ctx->mp_has(ctx->mp_half, mp_root(op->src[1]));\n    auto tile = get(halves ? "kernel_mp_slim_tile_half" : "kernel_mp_slim_tile_staged");\n    auto tail = get(halves ? "kernel_mp_slim_tail_half" : "kernel_mp_slim_tail_staged");')
    host = replace_once(host, '            const char * name = "kernel_mp_gated_projection";',
                        '            const char * name = ctx->mp_has(ctx->mp_half, mp_root(mix->src[0])) ? "kernel_mp_gated_projection_half" : "kernel_mp_gated_projection";')
    src[HOST] = host
    values = src[NORM][src[NORM].index("kernel void kernel_mp_residual_norm("):]
    last = "    normalized[pos] = (value*scale)*weight[(row%weight_rows)*width + col];"
    src[NORM] += clone(values, "kernel_mp_residual_norm", "kernel_mp_residual_half", (("device float4 * normalized", "device half4 * normalized"),
                       (last, last.replace("= (value", "= half4((value").replace("col];", "col]);"))))
    math = src[MATMUL]
    gate = clone(math, "kernel_mp_gated_projection", "kernel_mp_gated_projection_half", (("device const float4 * hidden", "device const half4 * hidden"), ("fma(hidden[offset],", "fma(float4(hidden[offset]),")))
    slim = clone(math, "kernel_mp_slim", "kernel_mp_slim_half", (("device float * x [[buffer(2)]]", "device half * x [[buffer(2)]]"),))
    names = """typedef decltype(kernel_mp_slim_half<64, 64, 4, 32, true>) mp_slim_half_t;
template [[host_name("kernel_mp_slim_tile_half")]] kernel mp_slim_half_t kernel_mp_slim_half<64, 64, 4, 32, true>;
template [[host_name("kernel_mp_slim_tail_half")]] kernel mp_slim_half_t kernel_mp_slim_half<8, 32, 1, 64, true>;
"""
    src[MATMUL] = math + "\n#ifdef GGML_METAL_HAS_TENSOR" + gate + slim + names + "#endif\n"
    return src


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    audit = mode.endswith("Audit")
    return apply(stage.patch_sources(raw, "promptExact" + ("Audit" if audit else "")), PARTS, audit)


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
