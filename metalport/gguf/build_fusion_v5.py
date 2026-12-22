"""Build paired b13044 Metal backends for projection, RMS and cache fusion."""

from pathlib import Path

from . import build_prefill_v4 as previous
from .build_moe import build_variants, replace_once
from .build_prefill import HOST, CONTEXT, instrument

TABLE = "ggml-metal-fusion.cpp"
HEADER = "ggml-metal-fusion.h"
NORM = "kernels/norm.metal"
MISC = "kernels/misc.metal"
SSM = "kernels/ssm.metal"
HASHES = {
    **previous.HASHES,
    SSM: "a3f006c23ddb4c5aea74c5ba637051e07d22dd4ad70c756fa0be667f4670f832",
    TABLE: "cd4446b5dbc4295dbc980f76051e68ab9d303bf5eb5f2a4d0a54e84f2bc6adf9",
    HEADER: "53d5276565dbf7566fc76b3be23336914a5aad439f0dd94d65e550fc5ba7fc5e",
    NORM: "ecb03c021c30fe493d53b5dc65f82b650b4249ddc996378ace0f2e3b5d76434b",
    MISC: "2915c1c1f9bef8772a5e2392fd047f6de334464ba2abea173214da666bbf43aa",
}

CHECK = r"""
static bool mp_overlaps(const ggml_tensor * a, const ggml_tensor * b) {
    const uintptr_t x = uintptr_t(a->data), y = uintptr_t(b->data);
    return !x || !y || (x <= y ? y-x < ggml_nbytes(a) : x-y < ggml_nbytes(b));
}

static bool mp_residual_norm_check(
        const ggml_metal_fusion *, const ggml_tensor * const * nodes,
        const ggml_cgraph *, const int *, int, ggml_metal_fusion_mode mode) {
    const auto * update = nodes[0];
    const auto * norm = nodes[1];
    const auto * mul = nodes[2];
    const auto * w = mul->src[1];
    const bool hc = update->op == GGML_OP_DSV4_HC_POST;
    if (norm->src[0] != update || mul->src[0] != norm || !w || w == norm ||
        w == update || update->ne[0] < 128 || update->ne[0] > 2048 ||
        update->ne[0] % 128 || update->ne[3] != 1 || (mode == GGML_METAL_FUSION_FULL && ggml_nrows(update) < 32) ||
        ggml_nrows(update) > INT32_MAX || update->src[3] ||
        !ggml_are_same_shape(update->src[1], update) ||
        (!hc && !ggml_are_same_shape(update->src[0], update)) ||
        (hc && (update->ne[1] != 4 || !update->src[2])) ||
        w->ne[0] != update->ne[0] || w->ne[2] != 1 || w->ne[3] != 1 ||
        (w->ne[1] != 1 && w->ne[1] != update->ne[1])) {
        return false;
    }
    const ggml_tensor * inputs[] = { update->src[0], update->src[1], w, update->src[2] };
    auto eligible = [mode](const ggml_tensor * t) {
        return t->type == GGML_TYPE_F32 && ggml_is_contiguous(t) &&
            (mode != GGML_METAL_FUSION_FULL || (t->data && uintptr_t(t->data)%16 == 0));
    };
    if (!eligible(update) || !eligible(norm) || !eligible(mul)) return false;
    for (auto * input : inputs) {
        if (!input) continue;
        if (!eligible(input)) return false;
        if (mode == GGML_METAL_FUSION_FULL &&
            (mp_overlaps(input, update) || mp_overlaps(input, mul))) return false;
    }
    return mode != GGML_METAL_FUSION_FULL || !mp_overlaps(update, mul);
}
"""

PATTERNS = """
    { GGML_METAL_FUSION_MP_RESIDUAL, { GGML_OP_DSV4_HC_POST, GGML_OP_RMS_NORM, GGML_OP_MUL },
      {0}, false, mp_residual_norm_check },
    { GGML_METAL_FUSION_MP_RESIDUAL, { GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL },
      {0}, false, mp_residual_norm_check },
"""

ENCODE = """
static int mp_residual_norm(ggml_metal_op_t ctx, int idx, const ggml_metal_fusion * fusion) {
    const auto * update = ctx->node(idx);
    const auto * norm = ctx->node(idx + 1);
    const auto * mul = ctx->node(idx + 2);
    uint32_t streams = update->op == GGML_OP_DSV4_HC_POST ? 4 : 1;
    uint32_t weight_rows = mul->src[1]->ne[1];
    float eps = ggml_get_op_params_f32(norm, 0);
    const char * name = "kernel_mp_residual_norm";
    auto pipeline = ggml_metal_library_get_pipeline(ctx->lib, name);
    if (!pipeline.pipeline) {
        pipeline = ggml_metal_library_compile_pipeline(ctx->lib, name, name, nullptr);
    }
    const int width = update->ne[0]/4;
    if (width > ggml_metal_pipeline_max_theads_per_threadgroup(pipeline)) return 1;
    auto enc = ctx->enc;
    ggml_metal_encoder_set_pipeline(enc, pipeline);
    ggml_metal_encoder_set_bytes(enc, &eps, sizeof(eps), 0);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(update->src[0]), 1);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(update->src[1]), 2);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(update->src[streams == 4 ? 2 : 0]), 3);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(mul->src[1]), 4);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(update), 5);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(mul), 6);
    ggml_metal_encoder_set_bytes(enc, &weight_rows, sizeof(weight_rows), 7);
    ggml_metal_encoder_set_bytes(enc, &streams, sizeof(streams), 8);
    ggml_metal_encoder_dispatch_threadgroups(enc, ggml_nrows(update), 1, 1, width, 1, 1);
    ctx->count_fusions(fusion);
    return 3;
}
"""


def residual(s):
    anchor = "    GGML_METAL_FUSION_NONE = 0,"
    s[HEADER] = replace_once(
        s[HEADER], anchor, anchor + "\n    GGML_METAL_FUSION_MP_RESIDUAL,"
    )
    anchor = "static const std::vector<ggml_metal_fusion> ggml_metal_fusions = {"
    s[TABLE] = replace_once(s[TABLE], anchor, CHECK + anchor + PATTERNS)
    anchor = "int ggml_metal_op_dsv4_hc(ggml_metal_op_t ctx, int idx) {"
    host = replace_once(
        s[HOST],
        anchor,
        ENCODE
        + anchor
        + """
    if (ctx->use_fusion() && ctx->node(idx)->op == GGML_OP_DSV4_HC_POST) {
        int n = 1;
        const auto * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_MP_RESIDUAL &&
            mp_residual_norm(ctx, idx, fusion) == 3) return 3;
    }""",
    )
    anchor = "        // snake activation autofuse: mul -> sin -> sqr -> mul -> add"
    s[HOST] = replace_once(
        host,
        anchor,
        """        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_MP_RESIDUAL) {
            if (mp_residual_norm(ctx, idx, fusion) == 3) return 3;
            n_fuse = 1;
            fusion = nullptr;
        }
"""
        + anchor,
    )
    s[NORM] += Path(__file__).with_name("residual_norm.metal").read_text()


GATE_CHECK = r"""
static bool mp_gate_check(const ggml_metal_fusion *, const ggml_tensor * const * nodes,
        const ggml_cgraph * gf, const int * indices, int idx, ggml_metal_fusion_mode mode) {
    const auto * mm = nodes[0];
    const auto * mix = nodes[1];
    const auto * x = mix->src[0];
    const auto * gate = mix->src[1];
    const auto * w = mm->src[0];
    const auto * b = mm->src[1];
    if (!ggml_get_op_params_i32(mix, 1) || gate->op != GGML_OP_RESHAPE ||
        gate->src[0] != mm || gate->view_src != mm || gate->view_offs ||
        mm->type != GGML_TYPE_F32 || mix->type != GGML_TYPE_F32 ||
        x->type != GGML_TYPE_F32 || b->type != GGML_TYPE_F32 || w->type != GGML_TYPE_Q6_K ||
        !ggml_is_matrix(w) || !ggml_is_matrix(b) || !ggml_is_contiguous(w) ||
        !ggml_is_contiguous(x) || !ggml_is_contiguous(gate) || !ggml_is_contiguous(mix) ||
        b->nb[0] != 4 || b->nb[1] != b->ne[0]*sizeof(float) ||
        b->ne[0]%256 || b->ne[0] > 1024 ||
        // One workgroup per 64 x 64 tile. Leave small grids to the stock
        // projection, which can parallelize all four streams independently.
        (mode == GGML_METAL_FUSION_FULL &&
            (b->ne[1] < 64 || ((b->ne[1]+63)/64)*(x->ne[0]/64) < 16)) ||
        // A reshape must preserve each token boundary, including for square matrices.
        mm->ne[0] != 4*x->ne[0] || mm->ne[1] != x->ne[2] ||
        x->ne[0]%64 || x->ne[1] != 4 || !ggml_are_same_shape(x, gate) ||
        ggml_prec_get_src(mm, 1) == GGML_PREC_F32 || ggml_get_src_scale(mm, 0) ||
        ggml_get_src_scale(mm, 1) || ggml_nelements(x) > INT32_MAX) return false;
    const int first = indices[idx], last = indices[idx+1];
    int mid = first + 1;
    while (mid < last && gf->nodes[mid] != gate) ++mid;
    if (mid == last) return false;
    const int raw[] = { first, mid, last };
    const ggml_op ops[] = { GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_DSV4_HC_PRE };
    if (!ggml_can_fuse_subgraph_ext(gf, raw, 3, ops, &last, 1)) return false;
    if (mode == GGML_METAL_FUSION_FULL) {
        if (uintptr_t(mix->data)%16 || uintptr_t(x->data)%16 ||
            uintptr_t(b->data)%4 || uintptr_t(w->data)%2) return false;
        for (const auto * input : {x, w, b}) {
            if (mp_overlaps(input, mix)) return false;
        }
    }
    return true;
}
"""
GATE_ENCODE = """
    if (ctx->use_fusion() && op->src[0]->type == GGML_TYPE_Q6_K &&
        ggml_metal_device_get_props(ctx->dev)->has_tensor &&
        ggml_metal_device_get_props(ctx->dev)->max_theadgroup_memory_size >= 16384) {
        int n = 1;
        const auto * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_MP_GATE) {
            const auto * mix = ctx->node(idx + 1);
            const char * name = "kernel_mp_gated_projection";
            auto pipeline = ggml_metal_library_get_pipeline(ctx->lib, name);
            if (!pipeline.pipeline) pipeline = ggml_metal_library_compile_pipeline(ctx->lib, name, name, nullptr);
            auto enc = ctx->enc;
            int dims[4] = {int(op->src[0]->ne[0]), int(mix->ne[0]), int(mix->ne[1]), 4};
            float scale = ggml_get_op_params_f32(mix, 0);
            ggml_metal_encoder_set_pipeline(enc, pipeline);
            ggml_metal_encoder_set_bytes(enc, dims, sizeof(dims), 0);
            ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[0]), 1);
            ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[1]), 2);
            ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(mix->src[0]), 3);
            ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(mix), 4);
            ggml_metal_encoder_set_bytes(enc, &scale, sizeof(scale), 5);
            ggml_metal_encoder_set_threadgroup_memory_size(enc, 16384, 0);
            ggml_metal_encoder_dispatch_threadgroups(enc, (dims[2]+63)/64, dims[1]/64, 1, 128, 1, 1);
            ctx->count_fusions(fusion);
            return n;
        }
    }
"""


def gate(s):
    k = previous.MATMUL
    anchor = "#endif // GGML_METAL_HAS_TENSOR"
    s[k] = replace_once(
        s[k],
        anchor,
        Path(__file__).with_name("gated_projection.metal").read_text() + anchor,
    )
    anchor = "    GGML_METAL_FUSION_NONE = 0,"
    s[HEADER] = replace_once(
        s[HEADER], anchor, anchor + "\n    GGML_METAL_FUSION_MP_GATE,"
    )
    anchor = "static const std::vector<ggml_metal_fusion> ggml_metal_fusions = {"
    s[TABLE] = replace_once(
        s[TABLE],
        anchor,
        GATE_CHECK
        + anchor
        + """
    { GGML_METAL_FUSION_MP_GATE, { GGML_OP_MUL_MAT, GGML_OP_RESHAPE, GGML_OP_DSV4_HC_PRE },
      {}, true, mp_gate_check },""",
    )
    anchor = "int ggml_metal_op_mul_mat(ggml_metal_op_t ctx, int idx) {\n    ggml_tensor * op = ctx->node(idx);"
    s[HOST] = replace_once(s[HOST], anchor, anchor + GATE_ENCODE)


CONV_CHECK = r"""
static bool mp_stream_check(const ggml_metal_fusion *, const ggml_tensor * const * nodes,
        const ggml_cgraph * gf, const int * indices, int idx, ggml_metal_fusion_mode mode) {
    const auto * cat = nodes[0];
    const auto * cpy = nodes[1];
    const auto * conv = nodes[2];
    const auto * silu = nodes[3];
    const auto * state = cat->src[0];
    const auto * projected = cat->src[1];
    const auto * tail = cpy->src[0];
    const auto * filter = conv->src[1];
    if (ggml_get_op_params_i32(cat, 0) != 0 || conv->src[0] != cat ||
        silu->src[0] != conv || ggml_get_unary_op(silu) != GGML_UNARY_OP_SILU ||
        !ggml_is_matrix(state) || !ggml_is_matrix(projected) ||
        state->ne[0] != 3 || filter->ne[0] != 4 ||
        projected->nb[1] != sizeof(float) || projected->nb[0]%sizeof(float) ||
        projected->nb[0]/sizeof(float) > INT32_MAX ||
        projected->type != GGML_TYPE_F32 || projected->ne[0] > INT32_MAX ||
        projected->ne[1] > INT32_MAX || tail->op != GGML_OP_VIEW ||
        tail->src[0] != cat || tail->view_src != cat ||
        tail->view_offs != projected->ne[0]*sizeof(float) ||
        tail->nb[0] != sizeof(float) || tail->nb[1] != cat->nb[1] ||
        !ggml_are_same_shape(state, tail) || ggml_nelements(cpy) != ggml_nelements(state)) return false;
    for (const auto * t : {state, cat, cpy, conv, silu, filter}) {
        if (t->type != GGML_TYPE_F32 || !ggml_is_contiguous(t)) return false;
    }
    if (mode == GGML_METAL_FUSION_FULL) {
        if (projected->ne[0] < 32 || !state->data || cpy->data != state->data) return false;
        if (mp_overlaps(state, silu)) return false;
        for (const auto * tensor : {state, projected, filter, silu}) {
            if (uintptr_t(tensor->data)%sizeof(float)) return false;
        }
        for (const auto * input : {projected, filter}) {
            if (mp_overlaps(input, state) || mp_overlaps(input, silu)) return false;
        }
    }
    int mid = indices[idx] + 1;
    while (mid < indices[idx+1] && gf->nodes[mid] != tail) ++mid;
    if (mid == indices[idx+1]) return false;
    const int raw[] = {indices[idx], mid, indices[idx+1], indices[idx+2], indices[idx+3]};
    const ggml_op ops[] = { GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_CPY, GGML_OP_SSM_CONV, GGML_OP_UNARY };
    const int outputs[] = {raw[2], raw[4]};
    return ggml_can_fuse_subgraph_ext(gf, raw, 5, ops, outputs, 2);
}
"""
CONV_ENCODE = """
    if (ctx->use_fusion()) {
        int n = 1;
        const auto * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_MP_STREAM) {
            const auto * src = op->src[1];
            const char * name = "kernel_mp_stream_conv";
            auto pipeline = ggml_metal_library_get_pipeline(lib, name);
            if (!pipeline.pipeline) pipeline = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
            uint32_t dims[4] = {uint32_t(src->ne[1]), uint32_t(src->ne[0]), uint32_t(src->nb[0]/4), 0};
            ggml_metal_encoder_set_pipeline(enc, pipeline);
            ggml_metal_encoder_set_bytes(enc, dims, sizeof(dims), 0);
            ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[0]), 1);
            ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(src), 2);
            ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(ctx->node(idx+2)->src[1]), 3);
            ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(ctx->node(idx+3)), 4);
            ggml_metal_encoder_dispatch_threadgroups(enc, (dims[0]+127)/128, (dims[1]+7)/8, 1, 128, 1, 1);
            ctx->count_fusions(fusion);
            return n;
        }
    }
"""


def stream(s):
    s[SSM] += Path(__file__).with_name("stream_conv.metal").read_text()
    anchor = "    GGML_METAL_FUSION_NONE = 0,"
    s[HEADER] = replace_once(
        s[HEADER], anchor, anchor + "\n    GGML_METAL_FUSION_MP_STREAM,"
    )
    anchor = "static const std::vector<ggml_metal_fusion> ggml_metal_fusions = {"
    s[TABLE] = replace_once(
        s[TABLE],
        anchor,
        CONV_CHECK
        + anchor
        + """
    { GGML_METAL_FUSION_MP_STREAM, { GGML_OP_CONCAT, GGML_OP_VIEW, GGML_OP_CPY, GGML_OP_SSM_CONV, GGML_OP_UNARY },
      {1}, true, mp_stream_check },""",
    )
    i = s[HOST].index("int ggml_metal_op_concat(")
    j = s[HOST].index("    GGML_TENSOR_LOCALS", i)
    s[HOST] = s[HOST][:j] + CONV_ENCODE + s[HOST][j:]


def patch_sources(raw, mode):
    if mode not in ("projection", "fusion", "diagnostic"):
        raise ValueError(mode)
    s = previous.patch_sources(raw, "projection")
    if mode == "projection":
        return s
    residual(s)
    gate(s)
    stream(s)
    if mode == "diagnostic":
        s[CONTEXT] = instrument(s[CONTEXT])
    return s


if __name__ == "__main__":
    build_variants(("projection", "fusion", "diagnostic"), HASHES, patch_sources)
