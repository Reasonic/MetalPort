"""Exact folds across nodes that the graph optimizer has moved apart.

The fusion table only joins neighbouring nodes. In a real Qwen4 prompt graph other nodes
sit between the parts, so historyDirect and normGate compiled but never matched. Here the
encoder looks ahead inside its own node range, checks every use and every write in
between, and skips the intermediate results that nobody else reads.

lateConv: the 8192 x 2051 joined copy in front of the recurrent convolution keeps only its
six rows that other nodes need. The convolution reads the rest from the projection.
lateGate: RMS norm, gamma, sigmoid gate and product of the recurrent output run in one pass
at the place of the product.
If any check fails, the ordinary nodes run.
"""
import re

from . import build_norm_gate as gate
from . import build_t_prompt_exact as exact
from .build_fusion_v5 import NORM, SSM
from .build_moe import build_variants, replace_once
from .build_prefill import HOST

HASHES = exact.HASHES
PARTS = ("lateConv", "lateGate")
MODES = tuple(m + a for m in PARTS + ("lateBoth", "slimStage_lateBoth") for a in ("", "Audit"))

STATE = r"""
    // Results that are never written, because one later node computes them itself.
    std::vector<const ggml_tensor *> mp_late;     // skipped nodes
    std::vector<const ggml_tensor *> mp_sparse;   // joined copies that hold only their first and last three rows
    static bool mp_has(const std::vector<const ggml_tensor *> & set, const ggml_tensor * t) {
        return std::find(set.begin(), set.end(), t) != set.end();
    }
    // The only reader is another node, and nothing else can see the data.
    bool mp_private(int i, int uses) const { return ggml_node_has_n_uses(gf, idxs[i], uses); }
    const ggml_tensor * mp_view_between(int a, int b, const ggml_tensor * src, ggml_op op) const {
        for (int i = idxs[a] + 1; i < idxs[b]; ++i)
            if (gf->nodes[i]->op == op && gf->nodes[i]->src[0] == src) return ggml_node_get_use_count(gf, i) == 1 ? gf->nodes[i] : nullptr;
        return nullptr;
    }
"""

HELPERS = r"""
// Some kernels keep scratch data behind their output, so count what was allocated.
static size_t mp_extent(const ggml_tensor * t) {
    return t->view_src || !t->buffer ? ggml_nbytes(t) : std::max(ggml_nbytes(t), ggml_backend_buft_get_alloc_size(t->buffer->buft, t));
}
static bool mp_apart(const ggml_tensor * a, const ggml_tensor * b) {
    const char * x = (const char *) a->data, * y = (const char *) b->data;
    return x + mp_extent(a) <= y || y + mp_extent(b) <= x;
}
static ggml_metal_pipeline_with_params mp_late_pipeline(ggml_metal_op_t ctx, const char * name) {
    auto p = ggml_metal_library_get_pipeline(ctx->lib, name);
    return p.pipeline ? p : ggml_metal_library_compile_pipeline(ctx->lib, name, name, nullptr);
}
"""

CONV_PLAN = r"""
// CONCAT [history, input] with two readers: a copy of the last three rows into the cache, and the convolution.
static bool mp_late_conv_plan(ggml_metal_op_t ctx, int idx) {
    const ggml_tensor * cat = ctx->node(idx), * hist = cat->src[0], * input = cat->src[1];
    const int64_t C = cat->ne[0], T = input->ne[1];
    if (!ctx->use_fusion() || ggml_get_op_params_i32(cat, 0) != 1 || cat->view_src || cat->type != GGML_TYPE_F32 || !ggml_is_matrix(cat) ||
        !ggml_is_contiguous(cat) || hist->type != GGML_TYPE_F32 || !ggml_is_matrix(hist) || !ggml_is_contiguous(hist) || hist->ne[1] != 3 ||
        input->type != GGML_TYPE_F32 || !ggml_is_matrix(input) || input->nb[0] != 4 || input->nb[1] % 4 || input->nb[1]/4 > INT32_MAX ||
        T < 64 || C < 64 || C > INT32_MAX || uintptr_t(input->data) % 4 || !ctx->mp_private(idx, 2) || !mp_apart(cat, input)) { @WHY1@ return false; }
    int at = -1;
    const int last = std::min(ctx->n_nodes() - 2, idx + 64);
    for (int i = idx + 1; i < last && at < 0; ++i) {
        const auto * n = ctx->node(i);
        if (n->op == GGML_OP_CONT && n->src[0]->op == GGML_OP_TRANSPOSE && n->src[0]->src[0] == cat) at = i;
    }
    if (at < 0) { @WHY2@ return false; }
    int n = 1;
    const auto * fusion = ctx->can_fuse(at, GGML_METAL_FUSION_FULL, &n);
    if (!fusion || ggml_metal_fusion_get_id(fusion) != GGML_METAL_FUSION_MP_REPLAY_CONV) { @WHY3@ return false; }
    const auto * x = ctx->mp_view_between(idx, at, cat, GGML_OP_TRANSPOSE), * tail = ctx->mp_view_between(idx, at, cat, GGML_OP_VIEW);
    if (!x || x != ctx->node(at)->src[0] || x->data != cat->data || x->nb[0] != cat->nb[1] || !tail || tail->type != GGML_TYPE_F32 ||
        tail->view_src != cat || tail->ne[0] != C || tail->ne[1] != 3 || !ggml_is_matrix(tail) || !ggml_is_contiguous(tail) ||
        tail->view_offs != size_t(T)*cat->nb[1]) { @WHY4@ return false; }
    if (!mp_apart(ctx->node(at + 2), input)) { @WHY5@ return false; }
    for (int i = idx + 1; i < at; ++i) if (!mp_apart(ctx->node(i), input)) { @WHY6@ return false; }
    auto copy = mp_late_pipeline(ctx, "kernel_mp_late_rows"), conv = mp_late_pipeline(ctx, "kernel_mp_late_conv");
    if (!copy.pipeline || !conv.pipeline) { @WHY7@ return false; }
    uint32_t dims[4] = {uint32_t(C), uint32_t(T), uint32_t(input->nb[1]/4), 0};
    ggml_metal_encoder_set_pipeline(ctx->enc, copy);
    ggml_metal_encoder_set_bytes(ctx->enc, dims, sizeof(dims), 0);
    ggml_metal_encoder_set_buffer(ctx->enc, ggml_metal_get_buffer_id(hist), 1);
    ggml_metal_encoder_set_buffer(ctx->enc, ggml_metal_get_buffer_id(input), 2);
    ggml_metal_encoder_set_buffer(ctx->enc, ggml_metal_get_buffer_id(cat), 3);
    ggml_metal_encoder_dispatch_threadgroups(ctx->enc, (dims[0] + 127)/128, 1, 1, 128, 1, 1);
    ctx->mp_sparse.push_back(cat);
    @TRACE@
    return true;
}
static void mp_late_conv_run(ggml_metal_op_t ctx, int idx, const ggml_tensor * cat) {
    const auto * out = ctx->node(idx + 2), * input = cat->src[1];
    uint32_t dims[4] = {uint32_t(out->ne[0]), uint32_t(out->ne[1]), uint32_t(input->nb[1]/4), 0};
    ggml_metal_encoder_set_pipeline(ctx->enc, mp_late_pipeline(ctx, "kernel_mp_late_conv"));
    ggml_metal_encoder_set_bytes(ctx->enc, dims, sizeof(dims), 0);
    ggml_metal_encoder_set_buffer(ctx->enc, ggml_metal_get_buffer_id(cat), 1);
    ggml_metal_encoder_set_buffer(ctx->enc, ggml_metal_get_buffer_id(input), 2);
    ggml_metal_encoder_set_buffer(ctx->enc, ggml_metal_get_buffer_id(ctx->node(idx + 1)->src[1]), 3);
    ggml_metal_encoder_set_buffer(ctx->enc, ggml_metal_get_buffer_id(out), 4);
    ggml_metal_encoder_dispatch_threadgroups(ctx->enc, (dims[0] + 127)/128, (dims[1] + 7)/8, 1, 128, 1, 1);
    ggml_metal_op_concurrency_add(ctx, cat);   // later writers of the projection must wait for this read
}
"""

GATE_PLAN = r"""
static bool mp_late_gate_shape(const ggml_tensor * x, const ggml_tensor * gamma, const ggml_tensor * z, const ggml_tensor * out) {
    if (out->ne[0] != 128 || out->ne[1] < 1 || out->ne[1] > 2048 || out->ne[2] < 256 || out->ne[3] != 1 || ggml_nelements(out) > INT32_MAX ||
        gamma->ne[0] != 128 || ggml_nrows(gamma) != 1 || z->nb[0] != 4 || z->nb[1] != 512 || z->nb[2] < size_t(out->ne[1])*512 ||
        z->nb[2] % 16 || z->nb[2]/16 > INT32_MAX || !ggml_is_contiguous(x) || !ggml_is_contiguous(out)) return false;
    for (const auto * t : {x, gamma, z, out})
        if (t->type != GGML_TYPE_F32 || !t->data || uintptr_t(t->data) % 16 || (t != gamma && !ggml_are_same_shape(t, out))) return false;
    return mp_apart(gamma, out) && mp_apart(z, out) && (x->data == out->data || mp_apart(x, out));
}
// First of RMS_NORM and SIGMOID whose results meet in one product further on. Skips all three intermediates.
static void mp_late_gate_plan(ggml_metal_op_t ctx, int idx) {
    const auto * first = ctx->node(idx);
    if (!ctx->use_fusion() || first->ne[0] != 128 || first->ne[2] < 256 ||
        !(first->op == GGML_OP_RMS_NORM || (first->op == GGML_OP_UNARY && ggml_get_unary_op(first) == GGML_UNARY_OP_SIGMOID))) return;
    const int last = std::min(ctx->n_nodes(), idx + 64);
    int norm = -1, scaled = -1, sig = -1, at = -1;
    for (int i = idx; i < last && at < 0; ++i) {
        const auto * n = ctx->node(i);
        if (n->op == GGML_OP_RMS_NORM && norm < 0) norm = i;
        else if (n->op == GGML_OP_UNARY && ggml_get_unary_op(n) == GGML_UNARY_OP_SIGMOID && sig < 0 && n->ne[0] == 128) sig = i;
        else if (n->op == GGML_OP_MUL && norm >= 0 && n->src[0] == ctx->node(norm)) scaled = i;
        else if (n->op == GGML_OP_MUL && scaled >= 0 && sig >= 0 && n->src[0] == ctx->node(scaled) && n->src[1] == ctx->node(sig)) at = i;
    }
    if (at < 0 || !ctx->mp_private(norm, 1) || !ctx->mp_private(scaled, 1) || !ctx->mp_private(sig, 1)) return;
    const auto * x = ctx->node(norm)->src[0], * gamma = ctx->node(scaled)->src[1], * z = ctx->node(sig)->src[0], * out = ctx->node(at);
    if (!mp_late_gate_shape(x, gamma, z, out)) return;
    for (int i = idx; i < at; ++i) if (i != norm && i != scaled && i != sig)
        for (const auto * t : {x, gamma, z}) if (!mp_apart(ctx->node(i), t)) return;
    auto p = mp_late_pipeline(ctx, "kernel_mp_norm_gate128");
    if (!p.pipeline || ggml_metal_pipeline_max_theads_per_threadgroup(p) < 32) return;
    for (int i : {norm, scaled, sig}) ctx->mp_late.push_back(ctx->node(i));
}
static void mp_late_gate_run(ggml_metal_op_t ctx, const ggml_tensor * out) {
    const auto * scaled = out->src[0], * sig = out->src[1], * norm = scaled->src[0], * x = norm->src[0], * z = sig->src[0];
    // The skipped nodes would have waited for x and z. Wait for them here.
    for (const auto * t : {norm, scaled, sig, out}) if (!ggml_metal_op_concurrency_check(ctx, t)) { ggml_metal_op_concurrency_reset(ctx); break; }
    const float eps = ggml_get_op_params_f32(norm, 0);
    uint32_t layout[2] = { uint32_t(out->ne[1])*32, uint32_t(z->nb[2]/16) };
    ggml_metal_encoder_set_pipeline(ctx->enc, mp_late_pipeline(ctx, "kernel_mp_norm_gate128"));
    ggml_metal_encoder_set_bytes(ctx->enc, (void *) &eps, sizeof(eps), 0);
    ggml_metal_encoder_set_bytes(ctx->enc, layout, sizeof(layout), 1);
    ggml_metal_encoder_set_buffer(ctx->enc, ggml_metal_get_buffer_id(x), 2);
    ggml_metal_encoder_set_buffer(ctx->enc, ggml_metal_get_buffer_id(scaled->src[1]), 3);
    ggml_metal_encoder_set_buffer(ctx->enc, ggml_metal_get_buffer_id(z), 4);
    ggml_metal_encoder_set_buffer(ctx->enc, ggml_metal_get_buffer_id(out), 5);
    ggml_metal_encoder_dispatch_threadgroups(ctx->enc, out->ne[1], out->ne[2], 1, 32, 1, 1);
    for (const auto * t : {norm, scaled, sig, out}) ggml_metal_op_concurrency_add(ctx, t);
    @TRACE@
}
"""

GATE_HOOK = r"""
    if (!ctx->mp_has(ctx->mp_late, node)) mp_late_gate_plan(ctx, idx);
    if (ctx->mp_has(ctx->mp_late, node)) return 1;
    if (node->op == GGML_OP_MUL && ctx->mp_has(ctx->mp_late, node->src[0]) && ctx->mp_has(ctx->mp_late, node->src[1])) {
        mp_late_gate_run(ctx, node);
        return 1;
    }
"""

SHADER = r"""
// Rows of the joined copy that other nodes read: the history, and the new tail for the cache.
kernel void kernel_mp_late_rows(constant uint4 & dims, device const uint * history, device const uint * input, device uint * out,
        uint c [[thread_position_in_grid]]) {
    if (c >= dims.x) return;
    FOR_UNROLL (uint j = 0; j < 3; ++j) {
        out[ulong(j)*dims.x + c] = history[ulong(j)*dims.x + c];
        out[ulong(dims.y + j)*dims.x + c] = input[ulong(dims.y - 3 + j)*dims.z + c];
    }
}
// kernel_mp_replay_conv, with the history from the joined copy and everything else from the projection.
kernel void kernel_mp_late_conv(constant uint4 & dims, device const float * history, device const float * input, device const float * filter,
        device float * result, uint2 pos [[thread_position_in_grid]]) {
    const uint channel = pos.x, start = pos.y*8;
    if (channel >= dims.x || start >= dims.y) return;
    const float4 weights = float4(*(device const packed_float4 *)(filter + 4ul*channel));
    device const float * before = start == 0 ? history + channel : input + ulong(start - 3)*dims.z + channel;
    const ulong step = start == 0 ? dims.x : dims.z;
    float4 window = float4(0.f, before[0], before[step], before[2*step]);
    device const float * row = input + ulong(start)*dims.z + channel;
    FOR_UNROLL (uint i = 0; i < 8; ++i) {
        if (start + i < dims.y) {
            window = float4(window.yzw, row[ulong(i)*dims.z]);
            const float v = dot(window, weights);
            result[ulong(start + i)*dims.x + channel] = v/(1.0f + exp(-v));
        }
    }
}
"""


def apply(src, parts, audit):
    host = src[HOST]
    mark = "    int n_nodes() const {"
    host = replace_once(host, mark, STATE + mark)
    late_conv = CONV_PLAN.replace("@TRACE@", r'std::fprintf(stderr, "MPTRACE LATECONV %d %d\n", int(C), int(T));' if audit else "")
    late_conv = re.sub(r"@WHY(\d)@", r'std::fprintf(stderr, "MPTRACE LATECONV no \1 %d %d uses\\n", int(cat->ne[0]), int(cat->ne[1]));' if audit else "", late_conv)
    late_gate = GATE_PLAN.replace("@TRACE@", r'std::fprintf(stderr, "MPTRACE LATEGATE %d %d\n", int(out->ne[1]), int(out->ne[2]));' if audit else "")
    mark = "static int ggml_metal_op_encode_impl(ggml_metal_op_t ctx, int idx) {"
    host = replace_once(host, mark, HELPERS + (late_conv if "lateConv" in parts else "") + (late_gate if "lateGate" in parts else "") + mark)
    if "lateConv" in parts:
        mark = "    GGML_TENSOR_LOCALS( int32_t, ne0, op->src[0], ne);"
        at = host.index("int ggml_metal_op_concat(ggml_metal_op_t ctx, int idx) {")
        head, tail = host[:at], host[at:]
        host = head + tail.replace(mark, "    if (mp_late_conv_plan(ctx, idx)) return 1;\n" + mark, 1)
        mark = "            const auto * x = op->src[0];\n            const auto * out = ctx->node(idx+2);\n            const char * name = \"kernel_mp_replay_conv\";"
        host = replace_once(host, mark, """            if (op->src[0]->view_src && ctx->mp_has(ctx->mp_sparse, op->src[0]->view_src)) {
                mp_late_conv_run(ctx, idx, op->src[0]->view_src);
                ctx->count_fusions(fusion);
                return n;
            }
""" + mark)
        src[SSM] += SHADER
    if "lateGate" in parts:
        mark = "    int n_fuse = 1;\n\n    // check if the current node can run concurrently"
        host = replace_once(host, mark, GATE_HOOK + mark)
        # Fast math may turn a product with 1/(1 + exp) into one division. The separate nodes cannot do that.
        src[NORM] += replace_once(gate.SHADER, "    out[pos] = weighted*activation;\n",
                                  "    {\n#pragma METAL fp math_mode(safe)\n        out[pos] = weighted*activation;\n    }\n")
    src[HOST] = host
    return src


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    audit = mode.endswith("Audit")
    parts = mode.removesuffix("Audit").replace("lateBoth", "_".join(PARTS)).split("_")
    if "slimStage" in parts:
        src = exact.patch_sources(raw, "slimStageAudit" if audit else "slimStage")
    else:
        src = exact.parent.patch_sources({f: raw[f] for f in exact.parent.HASHES}, "exactStackAudit" if audit else "exactStack")
        src[exact.BUFFER] = raw[exact.BUFFER]
    return apply(src, parts, audit)


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
