"""Exact: look-ahead folds of small steps, for draft checks of a few tokens and for prompts.

A check of four tokens starts well over a thousand small kernels of 2 to 8 microseconds, and
chains of them wait for each other. The earlier folds skipped short batches or needed
neighbouring nodes. These find their parts inside the encoder's node range, like build_t_prompt_late.

shortGate: RMS norm, gamma, sigmoid gate and product of the recurrent output, for any token count.
shortStream: sigmoid of the shared expert gate, its product and the addition to the expert output.
shortMix: scale and SiLU of the low-rank stream projection, and sigmoid and scale of the stream weights.
shortSigmoid: the interleaved attention gate without a copy, for any token count.
shortWeights: the residual update reads the raw stream weights, so sigmoid and scale need no kernel at all.
Products and sums keep the rounding of separate nodes. shortAll is all four on top of promptExact.
"""
from . import build_t_prompt_late as late
from . import build_t_prompt_stage as stage
from .build_fusion_v5 import NORM, TABLE
from .build_moe import build_variants, replace_once
from .build_prefill import HOST

HASHES = late.HASHES
PARTS = ("shortGate", "shortStream", "shortMix", "shortSigmoid", "shortWeights")
MODES = tuple(m + a for m in PARTS + ("shortAll",) for a in ("", "Audit")) + ("shortAllDump",)

COMMON = r"""
static bool mp_is_unary(const ggml_tensor * t, ggml_unary_op op) { return t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == op; }
static bool mp_plain(const ggml_tensor * t) { return t && t->type == GGML_TYPE_F32 && t->data && uintptr_t(t->data) % 16 == 0 && ggml_is_contiguous(t); }
// Nothing encoded between two places may write over a value that is now read later.
static bool mp_kept(ggml_metal_op_t ctx, int from, int to, const ggml_tensor * t) {
    for (int i = from + 1; i < to; ++i) if (!mp_apart(ctx->node(i), t)) return false;
    return true;
}
static void mp_late_wait(ggml_metal_op_t ctx, std::initializer_list<const ggml_tensor *> nodes) {
    for (const auto * t : nodes) if (!ggml_metal_op_concurrency_check(ctx, t)) { ggml_metal_op_concurrency_reset(ctx); break; }
}
static void mp_late_done(ggml_metal_op_t ctx, std::initializer_list<const ggml_tensor *> nodes) {
    for (const auto * t : nodes) ggml_metal_op_concurrency_add(ctx, t);
}
"""

STREAM = r"""
static void mp_short_stream_plan(ggml_metal_op_t ctx, int idx) {
    const auto * sig = ctx->node(idx);
    if (!ctx->use_fusion() || !mp_is_unary(sig, GGML_UNARY_OP_SIGMOID) || sig->ne[0] != 1 || !ggml_is_matrix(sig) || !ctx->mp_private(idx, 1)) return;
    const int last = std::min(ctx->n_nodes(), idx + 64);
    int mul = -1, at = -1;
    for (int i = idx + 1; i < last && at < 0; ++i) {
        const auto * n = ctx->node(i);
        if (n->op == GGML_OP_MUL && mul < 0 && n->src[1] == sig) mul = i;
        else if (n->op == GGML_OP_ADD && mul >= 0 && n->src[1] == ctx->node(mul)) at = i;
    }
    if (at < 0 || !ctx->mp_private(mul, 1)) return;
    const auto * z = sig->src[0], * product = ctx->node(mul), * x = product->src[0], * out = ctx->node(at), * skip = out->src[0];
    if (skip == product || !mp_plain(x) || !mp_plain(skip) || !mp_plain(out) || z->type != GGML_TYPE_F32 || !z->data || !ggml_is_contiguous(z) ||
        !ggml_is_matrix(out) || out->ne[0] < 512 || out->ne[0] % 512 || out->ne[1] != sig->ne[1] || !ggml_are_same_shape(z, sig) ||
        ggml_nelements(out) > INT32_MAX || !ggml_are_same_shape(x, out) || !ggml_are_same_shape(skip, out) || !ggml_are_same_shape(product, out) ||
        !mp_apart(z, out) || (x->data != out->data && !mp_apart(x, out)) || (skip->data != out->data && !mp_apart(skip, out)) ||
        !mp_kept(ctx, idx, at, z) || !mp_kept(ctx, mul, at, x)) return;
    auto p = mp_late_pipeline(ctx, "kernel_mp_short_stream");
    if (!p.pipeline || ggml_metal_pipeline_max_theads_per_threadgroup(p) < 128) return;
    ctx->mp_late.push_back(sig);
    ctx->mp_late.push_back(product);
}
static void mp_short_stream_run(ggml_metal_op_t ctx, const ggml_tensor * out) {
    const auto * product = out->src[1], * sig = product->src[1];
    mp_late_wait(ctx, {sig, product, out});
    auto enc = ctx->enc;
    uint32_t width = uint32_t(out->ne[0]/4);
    ggml_metal_encoder_set_pipeline(enc, mp_late_pipeline(ctx, "kernel_mp_short_stream"));
    ggml_metal_encoder_set_bytes(enc, &width, sizeof(width), 0);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(product->src[0]), 1);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(sig->src[0]), 2);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(out->src[0]), 3);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(out), 4);
    ggml_metal_encoder_dispatch_threadgroups(enc, width/128, out->ne[1], 1, 128, 1, 1);
    mp_late_done(ctx, {sig, product, out});
    @TRACE@
}
"""

MIX = r"""
// SCALE [M, T] with two views: the first columns go to SILU, the last ones hold the stream weights.
static void mp_short_mix_plan(ggml_metal_op_t ctx, int idx) {
    const auto * scale = ctx->node(idx);
    if (!ctx->use_fusion()) return;
    if (mp_is_unary(scale, GGML_UNARY_OP_SIGMOID)) {      // 4 stream weights: sigmoid, then a contiguous scaled copy
        if (scale->ne[0] != 4 || !ggml_is_matrix(scale) || !ctx->mp_private(idx, 1)) return;
        const int last = std::min(ctx->n_nodes(), idx + 64);
        for (int i = idx + 1; i < last; ++i) {
            const auto * out = ctx->node(i), * z = scale->src[0];
            if (out->src[0] != scale) continue;
            @WEIGHTS@
            if (out->op == GGML_OP_SCALE && ggml_get_op_params_f32(out, 0) == 2.0f && ggml_get_op_params_f32(out, 1) == 0.0f && mp_plain(out) &&
                ggml_are_same_shape(out, scale) && z->type == GGML_TYPE_F32 && z->data && z->nb[0] == 4 && z->nb[1] % 4 == 0 &&
                z->nb[1]/4 <= INT32_MAX && ggml_is_matrix(z) && mp_apart(z, out) && mp_kept(ctx, idx, i, z) &&
                mp_late_pipeline(ctx, "kernel_mp_short_weights").pipeline) ctx->mp_late.push_back(scale);
            return;
        }
        return;
    }
    if (scale->op != GGML_OP_SCALE || !ggml_is_matrix(scale) || scale->ne[0] < 64 || scale->ne[0] > 4096 || scale->view_src || !mp_plain(scale) ||
        ggml_get_op_params_f32(scale, 0) != 0.25f || ggml_get_op_params_f32(scale, 1) != 0.0f || !mp_plain(scale->src[0]) ||
        !ggml_are_same_shape(scale, scale->src[0]) || !ctx->mp_private(idx, 2)) return;
    const auto * raw = scale->src[0];
    if (raw->data != scale->data && !mp_apart(raw, scale)) return;
    const int last = std::min(ctx->n_nodes(), idx + 64);
    for (int i = idx + 1; i < last; ++i) {
        const auto * out = ctx->node(i), * view = out->src[0];
        if (!view || view->view_src != scale) continue;
        // The first reader must be the SILU. Any other order keeps the ordinary nodes.
        if (mp_is_unary(out, GGML_UNARY_OP_SILU) && view->view_offs == 0 && view->ne[0] % 32 == 0 && view->ne[0] < scale->ne[0] &&
            view->ne[1] == scale->ne[1] && view->nb[1] == scale->nb[1] && ggml_is_matrix(view) && mp_plain(out) && ggml_are_same_shape(out, view) &&
            mp_apart(out, raw) && mp_apart(out, scale) && mp_kept(ctx, idx, i, raw) && mp_kept(ctx, idx, i, scale) &&
            mp_late_pipeline(ctx, "kernel_mp_short_mix").pipeline) ctx->mp_late.push_back(scale);
        return;
    }
}
static void mp_short_mix_run(ggml_metal_op_t ctx, const ggml_tensor * out) {
    auto enc = ctx->enc;
    if (out->op == GGML_OP_SCALE) {
        const auto * sig = out->src[0], * z = sig->src[0];
        mp_late_wait(ctx, {sig, out});
        int dims[2] = {int(z->nb[1]/4), int(out->ne[1])};
        ggml_metal_encoder_set_pipeline(enc, mp_late_pipeline(ctx, "kernel_mp_short_weights"));
        ggml_metal_encoder_set_bytes(enc, dims, sizeof(dims), 0);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(z), 1);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(out), 2);
        ggml_metal_encoder_dispatch_threadgroups(enc, (int(out->ne[1]) + 31)/32, 1, 1, 32, 1, 1);
        mp_late_done(ctx, {sig, out});
        return;
    }
    const auto * scale = out->src[0]->view_src;
    mp_late_wait(ctx, {scale, out});
    int dims[4] = {int(scale->ne[0]), int(out->ne[0]), int(out->ne[1]), 0};
    ggml_metal_encoder_set_pipeline(enc, mp_late_pipeline(ctx, "kernel_mp_short_mix"));
    ggml_metal_encoder_set_bytes(enc, dims, sizeof(dims), 0);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(scale->src[0]), 1);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(scale), 2);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(out), 3);
    ggml_metal_encoder_dispatch_threadgroups(enc, (dims[0] + 31)/32, dims[2], 1, 32, 1, 1);
    mp_late_done(ctx, {scale, out});
    @TRACE@
}
"""

WEIGHTS = r"""if (mp_weights_plan(ctx, idx, i)) { ctx->mp_late.push_back(scale); ctx->mp_late.push_back(out); return; }"""
WEIGHTS_PLAN = r"""
// SIGMOID, SCALE 2 and the residual update that alone reads them.
static bool mp_weights_plan(ggml_metal_op_t ctx, int idx, int at) {
    const auto * sig = ctx->node(idx), * out = ctx->node(at), * z = sig->src[0];
    if (out->op != GGML_OP_SCALE || ggml_get_op_params_f32(out, 0) != 2.0f || ggml_get_op_params_f32(out, 1) != 0.0f || !ctx->mp_private(at, 1) ||
        !ggml_are_same_shape(out, sig) || z->type != GGML_TYPE_F32 || !z->data || uintptr_t(z->data) % 4 || z->nb[0] != 4 || z->nb[1] % 4 ||
        z->nb[1]/4 > INT32_MAX || !ggml_is_matrix(z)) return false;
    const int last = std::min(ctx->n_nodes() - 2, idx + 64);
    for (int j = at + 1; j < last; ++j) {
        const auto * post = ctx->node(j);
        if (post->op != GGML_OP_DSV4_HC_POST || post->src[2] != out) continue;
        int n = 1;
        const auto * fusion = ctx->can_fuse(j, GGML_METAL_FUSION_FULL, &n);
        if (!fusion || ggml_metal_fusion_get_id(fusion) != GGML_METAL_FUSION_MP_RESIDUAL || post->ne[1] != 4 || post->ne[2] != out->ne[1] ||
            !mp_kept(ctx, idx, j + 3, z)) return false;
        auto p = mp_late_pipeline(ctx, "kernel_mp_residual_open"), q = mp_late_pipeline(ctx, "kernel_mp_residual_norm");
        return p.pipeline && q.pipeline && post->ne[0]/4 <= std::min(ggml_metal_pipeline_max_theads_per_threadgroup(p), ggml_metal_pipeline_max_theads_per_threadgroup(q));
    }
    return false;
}
"""
WEIGHTS_RUN = """    if (node->op == GGML_OP_DSV4_HC_POST && ctx->mp_has(ctx->mp_late, node->src[2])) mp_late_wait(ctx, {node->src[2]->src[0]});
"""

HOOK = r"""
    if (!ctx->mp_has(ctx->mp_late, node)) { @PLANS@ }
    if (ctx->mp_has(ctx->mp_late, node)) return 1;
    @RUNS@
"""
STREAM_RUN = """if (node->op == GGML_OP_ADD && node->src[1]->op == GGML_OP_MUL && ctx->mp_has(ctx->mp_late, node->src[1])) { mp_short_stream_run(ctx, node); return 1; }
"""
MIX_RUN = """    if ((node->op == GGML_OP_SCALE && ctx->mp_has(ctx->mp_late, node->src[0])) ||
        (mp_is_unary(node, GGML_UNARY_OP_SILU) && node->src[0]->view_src && node->src[0]->view_src->op == GGML_OP_SCALE && ctx->mp_has(ctx->mp_late, node->src[0]->view_src))) {
        mp_short_mix_run(ctx, node);
        return 1;
    }
"""

STREAM_SHADER = r"""
// Sigmoid, product and sum keep the rounding of three separate nodes.
kernel void kernel_mp_short_stream(constant uint & width, device const float4 * x, device const float * gate, device const float4 * skip,
        device float4 * out, uint2 tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint at = tile.y*width + tile.x*128u + tid;
    const float open = 1 / (1 + exp(-gate[tile.y]));
    {
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
        const float4 product = x[at]*open;
        out[at] = skip[at] + product;
    }
}
"""
MIX_SHADER = r"""
// The factors are powers of two, so scaling is exact and cannot change a rounding.
kernel void kernel_mp_short_mix(constant int4 & dims, device const float * raw, device float * scaled, device float * out,
        uint2 tile [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const int c = tile.x*32 + lane;
    if (c >= dims.x) return;
    const float x = 0.25f*raw[ulong(tile.y)*dims.x + c];
    if (c < dims.y) out[ulong(tile.y)*dims.y + c] = x / (1 + exp(-x));
    else scaled[ulong(tile.y)*dims.x + c] = x;
}
kernel void kernel_mp_short_weights(constant int2 & dims, device const float * z, device float4 * out, uint t [[thread_position_in_grid]]) {
    if (int(t) >= dims.y) return;
    device const packed_float4 * row = (device const packed_float4 *)(z + ulong(t)*dims.x);
    out[t] = 2.0f*(1 / (1 + exp(-float4(*row))));
}
"""


def apply(src, parts, audit):
    host = src[HOST]
    say = lambda text: f'std::fprintf(stderr, "MPTRACE {text} %d %d\\n", int(out->ne[0]), int(out->ne[1]));' if audit else ""
    if "shortGate" in parts:
        host = replace_once(host, "|| out->ne[2] < 256 || out->ne[3] != 1 || ggml_nelements(out) > INT32_MAX ||\n        gamma->ne[0]",
                            "|| out->ne[3] != 1 || ggml_nelements(out) > INT32_MAX ||\n        gamma->ne[0]")
        host = replace_once(host, "if (!ctx->use_fusion() || first->ne[0] != 128 || first->ne[2] < 256 ||", "if (!ctx->use_fusion() || first->ne[0] != 128 ||")
        # Inputs may be produced between the two branches. They only have to last from their reader to the product.
        host = replace_once(host, """    for (int i = idx; i < at; ++i) if (i != norm && i != scaled && i != sig)
        for (const auto * t : {x, gamma, z}) if (!mp_apart(ctx->node(i), t)) return;
""", """    for (int i = norm + 1; i < at; ++i) if (i != scaled && i != sig && (!mp_apart(ctx->node(i), x) || !mp_apart(ctx->node(i), gamma))) return;
    for (int i = sig + 1; i < at; ++i) if (i != norm && i != scaled && !mp_apart(ctx->node(i), z)) return;
""")
    code, plans, runs = COMMON, "", ""
    if "shortStream" in parts:
        code += STREAM.replace("@TRACE@", say("SHORTSTREAM"))
        plans += "mp_short_stream_plan(ctx, idx); "
        runs += STREAM_RUN
        src[NORM] += STREAM_SHADER
    if "shortMix" in parts:
        weights = "shortWeights" in parts
        if weights:
            code += WEIGHTS_PLAN
            runs += WEIGHTS_RUN
            host = replace_once(host, "    ggml_metal_encoder_dispatch_threadgroups(enc, ggml_nrows(update), 1, 1, width, 1, 1);", """    const auto * open = streams == 4 && ctx->mp_has(ctx->mp_late, update->src[2]) ? update->src[2]->src[0] : nullptr;
    if (open) {
        int step = int(open->src[0]->nb[1]/4);
        ggml_metal_encoder_set_pipeline(enc, ggml_metal_library_get_pipeline(ctx->lib, "kernel_mp_residual_open"));
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(open->src[0]), 3);
        ggml_metal_encoder_set_bytes(enc, &step, sizeof(step), 9);
        """ + (r'std::fprintf(stderr, "MPTRACE SHORTWEIGHTS %d\n", int(update->ne[2]));' if audit else "") + """
    }
    ggml_metal_encoder_dispatch_threadgroups(enc, ggml_nrows(update), 1, 1, width, 1, 1);
    if (open) ggml_metal_op_concurrency_add(ctx, open);""")
            start = src[NORM].index("kernel void kernel_mp_residual_norm(")
            kernel = src[NORM][start:src[NORM].index("\n}\n", start) + 3]
            kernel = replace_once(kernel, "kernel_mp_residual_norm(", "kernel_mp_residual_open(")
            kernel = replace_once(kernel, "        constant uint & streams,\n", "        constant uint & streams,\n        constant int & step,\n")
            kernel = replace_once(kernel, """    const float4 value = streams == 1 ? x[pos] + residual[pos] :
        x[ulong(row/streams)*width + col]*coefficients[row] + residual[pos];""", """    // Rounded like the separate sigmoid and scale nodes, then used as an ordinary number.
    const float amount = 2.0f*(1 / (1 + exp(-coefficients[ulong(row/streams)*step + row%streams])));
    float4 value;
    {
#pragma METAL fp math_mode(safe)
        value = x[ulong(row/streams)*width + col]*amount + residual[pos];
    }""")
            src[NORM] += "\n" + kernel
        code += MIX.replace("@TRACE@", say("SHORTMIX")).replace("@WEIGHTS@", WEIGHTS if weights else "")
        plans += "if (!ctx->mp_has(ctx->mp_late, node)) mp_short_mix_plan(ctx, idx); "
        runs += MIX_RUN
        src[NORM] += MIX_SHADER
    mark = "static int ggml_metal_op_encode_impl(ggml_metal_op_t ctx, int idx) {"
    host = replace_once(host, mark, code + mark)
    if plans:
        mark = "    int n_fuse = 1;\n\n    // check if the current node can run concurrently"
        host = replace_once(host, mark, HOOK.replace("@PLANS@", plans).replace("@RUNS@", runs) + mark)
    if "shortSigmoid" in parts:
        src[TABLE] = replace_once(src[TABLE], "gate->ne[2]<256 || gate->ne[2]>65535", "gate->ne[2]<1 || gate->ne[2]>65535")
    src[HOST] = host
    return src


# Diagnosis only: every node with its memory, and whether the encoder skipped it or waited before it.
DUMP = r"""
    {
        const auto * t = node;
        std::string line = "NODE " + std::to_string(ctx->mp_at(idx)) + " " + ggml_op_desc(t) + " " + t->name + (ctx->mp_has(ctx->mp_late, t) ? " LATE" : "") + (ggml_metal_op_concurrency_check(ctx, t) ? "" : " WAIT");
        char part[200];
        std::snprintf(part, sizeof(part), " [%dx%dx%d] @%zx+%zx <-", int(t->ne[0]), int(t->ne[1]), int(t->ne[2]), size_t(t->data), ggml_nbytes(t));
        line += part;
        for (int i = 0; i < GGML_MAX_SRC; ++i) if (const auto * x = t->src[i]) {
            std::snprintf(part, sizeof(part), " %s[%dx%dx%d]@%zx", x->name, int(x->ne[0]), int(x->ne[1]), int(x->ne[2]), size_t(x->data));
            line += part;
        }
        std::fprintf(stderr, "%s\\n", line.c_str());
    }
"""


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    if mode.endswith("Dump"):
        src = patch_sources(raw, mode.removesuffix("Dump"))
        host = replace_once(src[HOST], "    std::vector<const ggml_tensor *> mp_late; ", "    int mp_at(int i) const { return idxs[i]; }\n    std::vector<const ggml_tensor *> mp_late; ")
        mark = "    if (ctx->mp_has(ctx->mp_late, node)) return 1;\n    if (node->op == GGML_OP_MUL && ctx->mp_has(ctx->mp_late, node->src[0])"
        src[HOST] = replace_once(host, mark, DUMP + mark)
        return src
    audit, name = mode.endswith("Audit"), mode.removesuffix("Audit")
    src = stage.patch_sources(raw, "promptExact" + ("Audit" if audit else ""))
    return apply(src, PARTS if name == "shortAll" else ("shortMix", name) if name == "shortWeights" else (name,), audit)


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
