"""Exact: two folds that existed for prompt chunks only, now also for checks and draft steps of a few tokens.

fewResidual: the stream update, its RMS norm and the weight in one kernel from 4 rows on (was 32).
             This also takes in the sigmoid and the scale of the four stream weights where memory allows.
fewNorm:     RMS norm, weight and the ready sigmoid gate in one kernel, where the gate had to be computed earlier.
fewViews:    the graph optimizer took every reshape and view for a write to its base tensor. So one reshaped reader of a
             value kept all its other readers from running beside each other, for example the shared expert beside the
             experts. A view does no work. Only its place in the list matters: after the node that writes the data.
fewIdle:     the same for nodes of zero size, for example the clearing of recurrent states when no state needs it.
             They made the state loads of a linear layer wait for each other.
fewPack:     the optimizer moved several folds that follow each other as one block, for example the router with the
             experts. Nothing could run beside the second one. Now every fold is a block of its own.
fewHold:     a state load that a later fold takes in stays where the model put it. Moved ahead, the fold broke.
fewKeep:     memory of a small graph is kept for some groups of nodes after its last reader. The allocator gave it to
             a neighbour of that reader at once, and the two then had to wait for each other. Folds that read a value
             later than its own node did not match for the same reason.
fewSum:      the weighted sum of the eight experts and the gated shared expert in one kernel.
fewMix:      the stream projection with its scale and SiLU read the weights again for each of the four tokens. exactStack
             reads them once. Now the fold does too, with the reduction of kernel_mul_mv_q8_0_f32_columns_sync.
fewWindow:   the window fold refused when the new rows were computed after the history was loaded, because their producer
             writes the rows the fold reads. That is the value it needs. Only later writers are a danger.
fewLong:     not in fewLast. The staged kernels for few outputs also run above 2,048 tokens: limit 160 instead of 128 tiles of
             64 outputs x 128 tokens, enough for the 8,192x260 projection at 4,096 tokens. 256 also took in the 512-wide outputs and lost 0.9%.
fewBig:      the new order only for graphs of 1,000 nodes or more. In small graphs, such as the draft head's, it cost time:
             17 ms in the prompt phase and 0.07 ms per cycle.
fewQuick:    the same answers from the range lists in less CPU time. Two small bit sets of buffer ids rule out most conflicts
             before the list is walked. The new order asks far more often, and a graph is ordered anew when its shape changes.
fewClaim:    nodes that a late kernel makes unnecessary are never written. They no longer claim their memory.
"""
from . import build_t_prompt_more as more
from .build_fusion_v5 import NORM, TABLE
from .build_moe import build_variants, replace_once
from .build_prefill import HOST

HASHES = more.HASHES
COMMON = more.COMMON
METAL = "ggml-metal.cpp"
MV = more.MATVEC
GROUPS = {"fewResidual": ("fewResidual",), "fewNorm": ("fewNorm",), "fewFold": ("fewResidual", "fewNorm"), "fewViews": ("fewViews",),
          "fewAll": ("fewResidual", "fewNorm", "fewViews"), "fewIdle": ("fewResidual", "fewNorm", "fewViews", "fewIdle"),
          "fewPack": ("fewResidual", "fewNorm", "fewViews", "fewPack"), "fewClaim": ("fewResidual", "fewNorm", "fewViews", "fewClaim"),
          "fewMost": ("fewResidual", "fewNorm", "fewViews", "fewIdle", "fewPack", "fewClaim"),
          "fewHold": ("fewResidual", "fewNorm", "fewViews", "fewIdle", "fewPack", "fewClaim", "fewHold"),
          "fewKeep3": ("fewResidual", "fewNorm", "fewViews", "fewIdle", "fewPack", "fewClaim", "fewHold", "fewKeep3"),
          "fewKeep16": ("fewResidual", "fewNorm", "fewViews", "fewIdle", "fewPack", "fewClaim", "fewHold", "fewKeep16"),
          "fewSum": ("fewResidual", "fewNorm", "fewViews", "fewIdle", "fewPack", "fewClaim", "fewHold", "fewKeep16", "fewSum"),
          "fewMix": ("fewResidual", "fewNorm", "fewViews", "fewMix"),
          "fewShort": ("fewResidual", "fewNorm", "fewViews", "fewIdle", "fewPack", "fewClaim", "fewHold", "fewSum"),
          "fewBest": ("fewResidual", "fewNorm", "fewViews", "fewIdle", "fewPack", "fewClaim", "fewHold", "fewMix"),
          "fewLast": ("fewResidual", "fewNorm", "fewViews", "fewIdle", "fewPack", "fewClaim", "fewHold", "fewMix", "fewWindow"),
          "fewBig": ("fewResidual", "fewNorm", "fewViews", "fewIdle", "fewPack", "fewClaim", "fewHold", "fewMix", "fewWindow", "fewBig"),
          "fewQuick": ("fewResidual", "fewNorm", "fewViews", "fewIdle", "fewPack", "fewClaim", "fewHold", "fewMix", "fewWindow", "fewBig", "fewQuick"),
          "fewLong": ("fewResidual", "fewNorm", "fewViews", "fewIdle", "fewPack", "fewClaim", "fewHold", "fewMix", "fewWindow", "fewLong"),
          "fewBestKeep": ("fewResidual", "fewNorm", "fewViews", "fewIdle", "fewPack", "fewClaim", "fewHold", "fewMix", "fewKeep3")}
MODES = tuple(g + a for g in GROUPS for a in ("", "Audit")) + ("fewAllDump", "fewMostDump", "fewSumDump")

CODE = r"""
// RMS_NORM and its weight wait for the product with a sigmoid that is already computed.
static void mp_few_norm_plan(ggml_metal_op_t ctx, int idx) {
    const auto * norm = ctx->node(idx);
    if (!ctx->use_fusion() || norm->op != GGML_OP_RMS_NORM || norm->ne[0] != 128 || norm->ne[2] > 8 || norm->ne[3] != 1 || !ctx->mp_private(idx, 1)) return;
    const int last = std::min(ctx->n_nodes(), idx + 32);
    int scaled = -1, at = -1;
    for (int i = idx + 1; i < last && at < 0; ++i) {
        const auto * n = ctx->node(i);
        if (n->op != GGML_OP_MUL) continue;
        if (scaled < 0 && n->src[0] == norm) scaled = i;
        else if (scaled >= 0 && n->src[0] == ctx->node(scaled)) at = i;
    }
    if (at < 0 || !ctx->mp_private(scaled, 1)) return;
    const auto * x = norm->src[0], * gamma = ctx->node(scaled)->src[1], * out = ctx->node(at), * sig = out->src[1];
    if (!mp_is_unary(sig, GGML_UNARY_OP_SIGMOID) || ctx->mp_has(ctx->mp_late, sig) || gamma->ne[0] != 128 || ggml_nrows(gamma) != 1 ||
        out->ne[1] < 1 || out->ne[1] > 2048 || !ggml_are_same_shape(x, out) || !ggml_are_same_shape(sig, out) || !ggml_are_same_shape(norm, out)) return;
    for (const auto * t : {x, gamma, sig, out}) if (!mp_plain(t)) return;
    if (!mp_apart(gamma, out) || (x->data != out->data && !mp_apart(x, out)) || (sig->data != out->data && !mp_apart(sig, out)) || !mp_apart(sig, x)) return;
    // The sigmoid may be encoded before or after the norm, but it must be there, untouched, at the product.
    int made = idx;
    for (int i = idx + 1; i < at; ++i) if (ctx->node(i) == sig) made = i;
    for (int i = idx + 1; i < at; ++i) if (i != scaled && (!mp_apart(ctx->node(i), x) || !mp_apart(ctx->node(i), gamma) || (i > made && !mp_apart(ctx->node(i), sig)))) return;
    auto p = mp_late_pipeline(ctx, "kernel_mp_few_norm");
    if (!p.pipeline || ggml_metal_pipeline_max_theads_per_threadgroup(p) < 32) return;
    ctx->mp_late.push_back(norm);
    ctx->mp_late.push_back(ctx->node(scaled));
}
static void mp_few_norm_run(ggml_metal_op_t ctx, const ggml_tensor * out) {
    const auto * scaled = out->src[0], * sig = out->src[1], * norm = scaled->src[0];
    mp_late_wait(ctx, {norm, scaled, out});
    const float eps = ggml_get_op_params_f32(norm, 0);
    auto enc = ctx->enc;
    ggml_metal_encoder_set_pipeline(enc, mp_late_pipeline(ctx, "kernel_mp_few_norm"));
    ggml_metal_encoder_set_bytes(enc, (void *) &eps, sizeof(eps), 0);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(norm->src[0]), 1);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(scaled->src[1]), 2);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(sig), 3);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(out), 4);
    ggml_metal_encoder_dispatch_threadgroups(enc, int(out->ne[1]*out->ne[2]), 1, 1, 32, 1, 1);
    mp_late_done(ctx, {norm, scaled, out});
    @TRACE@
}
"""
SHADER = r"""
// kernel_mp_norm_gate128 with a gate that is already a sigmoid. Every group reads its own row before it writes it.
kernel void kernel_mp_few_norm(constant float & eps, device const float4 * x, device const float4 * gamma, device const float4 * gate,
        device float4 * out, uint row [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const ulong pos = ulong(row)*32 + lane;
    const float4 value = x[pos];
    const float4 activation = gate[pos];
    const float partial = simd_sum(dot(value, value));
    const float total = simd_sum(lane == 0 ? partial : 0.0f);
    const float inv = 1.0f/sqrt(total/128.0f + eps);
    const float4 weighted = (value*inv)*gamma[lane];
    {
#pragma METAL fp math_mode(safe)
        out[pos] = weighted*activation;
    }
}
"""
RUN = """    if (!ctx->mp_has(ctx->mp_late, node)) mp_few_norm_plan(ctx, idx);
    if (ctx->mp_has(ctx->mp_late, node)) return 1;
    if (node->op == GGML_OP_MUL && node->src[0]->op == GGML_OP_MUL && ctx->mp_has(ctx->mp_late, node->src[0]) && !ctx->mp_has(ctx->mp_late, node->src[1])) { mp_few_norm_run(ctx, node); return 1; }
"""


SUM = r"""
// The weighted sum of eight experts waits for the shared expert, whose sigmoid and product already wait for the same ADD.
static bool mp_few_sum_nodes(const ggml_tensor * out, const ggml_tensor ** sum) {   // MUL and its seven ADDs
    const auto * t = out->src[0];
    for (int k = 7; k > 0; --k) {
        if (!t || t->op != GGML_OP_ADD) return false;
        sum[k] = t;
        t = t->src[0];
    }
    if (!t || !t->view_src || t->view_src->op != GGML_OP_MUL) return false;
    sum[0] = t->view_src;
    return true;
}
static bool mp_few_sum_plan(ggml_metal_op_t ctx, int idx) {
    const auto * mul = ctx->node(idx);
    if (!ctx->use_fusion() || mul->op != GGML_OP_MUL || mul->ne[1] != 8 || mul->ne[2] > 8 || mul->ne[3] != 1 || mul->ne[0] % 256) return false;
    int n = 1;
    const auto * fusion = ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &n);
    if (!fusion || ggml_metal_fusion_get_id(fusion) != GGML_METAL_FUSION_MOE_REDUCE || n != 8 || !ctx->mp_private(idx + 7, 1)) return false;
    const auto * all = ctx->node(idx + 7), * experts = mul->src[0], * weights = mul->src[1];
    const int last = std::min(ctx->n_nodes(), idx + 64);
    int at = -1;
    for (int i = idx + 8; i < last && at < 0; ++i) if (ctx->node(i)->op == GGML_OP_ADD && ctx->node(i)->src[0] == all) at = i;
    if (at < 0) return false;
    const auto * out = ctx->node(at), * product = out->src[1];
    const ggml_tensor * sum[8] = {};
    if (product->op != GGML_OP_MUL || !ctx->mp_has(ctx->mp_late, product) || !ctx->mp_has(ctx->mp_late, product->src[1]) || !mp_few_sum_nodes(out, sum)) return false;
    for (int k = 0; k < 8; ++k) if (sum[k] != ctx->node(idx + k)) return false;
    if (!mp_plain(experts) || weights->type != GGML_TYPE_F32 || !ggml_is_contiguous(weights) || ggml_nelements(weights) != 8*mul->ne[2] || !ggml_are_same_shape(experts, mul) ||
        out->ne[1] != mul->ne[2] || !mp_apart(experts, out) || !mp_apart(weights, out) || !mp_apart(product->src[0], out) || !mp_kept(ctx, idx + 7, at, experts) || !mp_kept(ctx, idx + 7, at, weights)) return false;
    auto p = mp_late_pipeline(ctx, "kernel_mp_few_sum");
    if (!p.pipeline || ggml_metal_pipeline_max_theads_per_threadgroup(p) < 256) return false;
    for (const auto * t : sum) ctx->mp_late.push_back(t);
    return true;
}
static void mp_few_sum_run(ggml_metal_op_t ctx, const ggml_tensor * out) {
    const ggml_tensor * s[8] = {}, * product = out->src[1], * sig = product->src[1];
    GGML_ASSERT(mp_few_sum_nodes(out, s));
    mp_late_wait(ctx, {s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7], sig, product, out});
    auto enc = ctx->enc;
    uint32_t width = uint32_t(out->ne[0]);
    ggml_metal_encoder_set_pipeline(enc, mp_late_pipeline(ctx, "kernel_mp_few_sum"));
    ggml_metal_encoder_set_bytes(enc, &width, sizeof(width), 0);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(s[0]->src[0]), 1);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(s[0]->src[1]), 2);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(product->src[0]), 3);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(sig->src[0]), 4);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(out), 5);
    ggml_metal_encoder_dispatch_threadgroups(enc, width/256, int(out->ne[1]), 1, 256, 1, 1);
    mp_late_done(ctx, {s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7], sig, product, out});
    @TRACE@
}
"""
MIX4_RUN = r"""    if (out->ne[1] == 4 && w->ne[1] % 2 == 0) {
        ggml_metal_encoder_set_pipeline(enc, mp_late_pipeline(ctx, "kernel_mp_few_mix4"));
        ggml_metal_encoder_dispatch_threadgroups(enc, args.ne01/2, 1, 1, 32, N_SG_Q8_0, 1);
    } else
"""
MIX4_SHADER = r"""
// kernel_mul_mv_q8_0_f32_columns_sync for four tokens, with the scale and SILU of its result. Scaling by a quarter is exact.
kernel void kernel_mp_few_mix4(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device float * scaled,
        device float * active,
        constant int & split,
        threadgroup float * partial [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr short NR0 = 2, NSG = N_SG_Q8_0, NW = N_SIMDWIDTH, NQ = 8;
    const int nb = args.ne00/QK8_0;
    const int r0 = tgpig.x*NR0;
    const uint64_t pitch = args.nb11/sizeof(float);
    device const float * y = (device const float *) src1;
    device const block_q8_0 * ax[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) ax[row] = (device const block_q8_0 *) (src0 + (r0 + row)*args.nb01);
    float sumf[4][NR0] = { 0.f };
    const short ix = tiisg/(NW/NQ);
    const short il = tiisg%(NW/NQ);
    const int ib0 = sgitg*NQ + ix;
    float yl[NQ];
    device const float * yb = y + ib0*QK8_0 + il*NQ;
    for (int ib = ib0; ib < nb; ib += NSG*NQ) {
        FOR_UNROLL (short c = 0; c < 4; ++c) {
            for (short i = 0; i < NQ; ++i) yl[i] = yb[i + c*pitch];
            for (short row = 0; row < NR0; row++) {
                device const int8_t * qs = ax[row][ib].qs + il*NQ;
                float sumq = 0.f;
                FOR_UNROLL (short i = 0; i < NQ; ++i) sumq += qs[i] * yl[i];
                sumf[c][row] += sumq*ax[row][ib].d;
            }
        }
        yb += NSG*NQ*QK8_0;
    }
    FOR_UNROLL (short c = 0; c < 4; ++c) FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const float sum = simd_sum(sumf[c][row]);
        if (tiisg == 0) partial[(c*NR0 + row)*NSG + sgitg] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sgitg != 0) return;
    FOR_UNROLL (short c = 0; c < 4; ++c) FOR_UNROLL (short row = 0; row < NR0; ++row) {
        const float part = tiisg < NSG ? partial[(c*NR0 + row)*NSG + tiisg] : 0.f;
        const float total = simd_sum(part);
        if (tiisg != 0) continue;
        const int at = r0 + row;
        float x;
        {
#pragma METAL fp math_mode(safe)
            x = 0.25f*total;
        }
        if (at < split) active[ulong(c)*split + at] = x / (1 + exp(-x));
        else scaled[ulong(c)*args.ne0 + at] = x;
    }
}
"""
SUM_SHADER = r"""
// kernel_moe_reduce_f32 followed by kernel_mp_short_stream, with the same rounding.
kernel void kernel_mp_few_sum(constant uint & width, device const float * experts, device const float * weights, device const float * x, device const float * gate,
        device float * out, uint2 tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint col = tile.x*256u + tid, at = tile.y*width + col, base = tile.y*8u*width + col;
    float sum = 0.0f;
    FOR_UNROLL (int e = 0; e < 8; ++e) {
        sum += experts[base + e*width] * weights[tile.y*8u + e];
    }
    const float open = 1 / (1 + exp(-gate[tile.y]));
    {
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
        const float product = x[at]*open;
        out[at] = sum + product;
    }
}
"""
CLAIM = r"""
#ifndef MP_NOTE
#define MP_NOTE(t) (void) (t)
#endif
// Is this memory written? A node that a late kernel makes unnecessary is not, except for the results that such a kernel stores itself.
static bool mp_written(ggml_metal_op_t ctx, const ggml_tensor * t) {
    const auto * r = t->view_src ? t->view_src : t;
    return !ctx->mp_has(ctx->mp_late, r) || (r->op == GGML_OP_SCALE && r->ne[0] > 4) || mp_is_unary(r, GGML_UNARY_OP_SILU);
}
static void mp_late_wait(ggml_metal_op_t ctx, std::initializer_list<const ggml_tensor *> nodes) {
    if (!ctx->mem_ranges) { ggml_metal_op_concurrency_reset(ctx); return; }
    bool free = true;
    for (const auto * t : nodes) {
        for (const auto * s : t->src) if (s && mp_written(ctx, s)) free = free && mp_range_free(ctx->mem_ranges, s, false);
        if (mp_written(ctx, t)) free = free && mp_range_free(ctx->mem_ranges, t, true);
    }
    if (!free) ggml_metal_op_concurrency_reset(ctx);
}
static void mp_late_done(ggml_metal_op_t ctx, std::initializer_list<const ggml_tensor *> nodes) {
    for (const auto * t : nodes) {
        MP_NOTE(t);
        if (!ctx->mem_ranges) continue;
        for (const auto * s : t->src) if (s && mp_written(ctx, s)) mp_range_claim(ctx->mem_ranges, s, false);
        if (mp_written(ctx, t)) mp_range_claim(ctx->mem_ranges, t, true);
    }
}
"""
KEEP = r"""
// Memory of small graphs is kept for some groups of nodes beyond its last reader, with the scheduler's own interface for it.
// Otherwise the allocator hands it to a neighbour of that reader, and the two must wait for each other.
static thread_local std::vector<int> mp_group;   // for every node of the optimized graph, the group that runs side by side
void mp_keep(ggml_cgraph * gf, void * user, void (*add)(void *, ggml_tensor *, ggml_tensor *)) {
    const auto group = std::move(mp_group);
    mp_group = {};
    const int n = gf->n_nodes;
    if (int(group.size()) != n || n == 0) return;
    const auto owner = [](ggml_tensor * t) { while (t->view_src) t = t->view_src; return t; };
    std::unordered_map<ggml_tensor *, int> made, last;
    std::vector<int> end(group.back() + 1, 0);
    for (int i = 0; i < n; ++i) {
        auto * t = gf->nodes[i];
        end[group[i]] = i;
        if (!t->view_src) made[t] = i;
        for (auto * s : t->src) if (s) last[owner(s)] = i;
    }
    for (int i = 0; i < n; ++i) {
        auto * t = gf->nodes[i];
        const auto it = last.find(t);
        if (t->view_src || t->op == GGML_OP_NONE || ggml_is_empty(t) || (t->flags & GGML_TENSOR_FLAG_OUTPUT) || it == last.end()) continue;
        // Results inside one fold are often computed in place. Only the scratch results of the experts are kept.
        if (group[it->second] == group[i] && t->op != GGML_OP_MUL_MAT_ID && t->op != GGML_OP_SOFT_MAX && t->op != GGML_OP_GLU) continue;
        const int until = end[std::min(group[it->second] + @GROUPS@, group.back())];
        if (until > it->second) add(user, t, gf->nodes[until]);
    }
}

"""
RANGES = """
// One access of one tensor, for kernels that carry out several nodes but write only some of them.
bool mp_range_free(ggml_mem_ranges_t mrs, const ggml_tensor * t, bool write) { return write ? ggml_mem_ranges_check_dst(mrs, t) : ggml_mem_ranges_check_src(mrs, t); }
void mp_range_claim(ggml_mem_ranges_t mrs, const ggml_tensor * t, bool write) { if (write) ggml_mem_ranges_add_dst(mrs, t); else ggml_mem_ranges_add_src(mrs, t); }

"""


def between(text, start, end):
    a = text.index(start)
    assert text.count(start) == 1
    return text[a:text.index(end, a) + len(end)]


def apply(src, parts, audit=False):
    if "fewResidual" in parts:
        src[TABLE] = replace_once(src[TABLE], "ggml_nrows(update) < 32", "ggml_nrows(update) < 4")
    if "fewViews" in parts:
        text = replace_once(src[COMMON], "                // disallow reordering of certain ops\n", """                // A view is ready as soon as the data it shows is written. It reads and writes nothing itself.
                if (mp_few && node1.is_empty() && node1.fused.empty()) {
                    bool ready = true;
                    for (const auto * s : node1.node->src) ready = ready && (!s || ggml_mem_ranges_check_src(mrs1, s));
                    if (node1.node->view_src) ready = ready && ggml_mem_ranges_check_src(mrs1, node1.node->view_src);
                    if (ready) {
                        res.push_back(i1);
                        used[i1] = true;
                    }
                    continue;
                }

                // disallow reordering of certain ops
""")
        # Views inside a fused group count as writes too, for example the reshaped input of the experts.
        for name, call in (("add", "ggml_mem_ranges_add_dst"), ("check", "ggml_mem_ranges_check_dst")):
            text = replace_once(text, f"const auto & h_{name} = [](ggml_mem_ranges_t mrs,", f"const auto & h_{name} = [mp_few](ggml_mem_ranges_t mrs,")
            text = replace_once(text, f"            if (!{call}(mrs, fused)) {{", f"            if (!(mp_few && ggml_op_is_empty(fused->op)) && !{call}(mrs, fused)) {{")
        src[COMMON] = replace_once(text, """        {
            h_add(mrs0, node0);
            res.push_back(i0);
        }""", """        {
            if (!(mp_few && node0.is_empty() && node0.fused.empty())) h_add(mrs0, node0);
            res.push_back(i0);
        }""")
    if "fewIdle" in parts:
        text = replace_once(src[COMMON], "    // helper to add node src and dst ranges\n", """    const auto mp_idle = [mp_few](const node_info & n) { return mp_few && n.fused.empty() && (n.is_empty() || ggml_is_empty(n.node)); };
    // helper to add node src and dst ranges
""")
        text = replace_once(text, "if (mp_few && node1.is_empty() && node1.fused.empty()) {", "if (mp_idle(node1)) {")
        text = replace_once(text, """                        used[i1] = true;
                    }
                    continue;""", """                        used[i1] = true;
                    } else if (!node1.is_empty()) {
                        h_add(mrs1, node1);
                    }
                    continue;""")
        text = replace_once(text, "if (!node0.is_empty() && !h_check(mrs0, node0)) {", "if (!node0.is_empty() && !mp_idle(node0) && !h_check(mrs0, node0)) {")
        src[COMMON] = replace_once(text, "if (!(mp_few && node0.is_empty() && node0.fused.empty())) h_add(mrs0, node0);", "if (!mp_idle(node0)) h_add(mrs0, node0);")
    if "fewHold" in parts:
        # Copies of no rows into the same cache do nothing, wherever they stand.
        src[HOST] = replace_once(src[HOST], "        if (part(i)) continue;\n", "        if (part(i) || ggml_is_empty(m)) continue;\n")
        src[COMMON] = replace_once(src[COMMON], "                // disallow reordering of certain ops\n", """                if (mp_few && node1.op() == GGML_OP_GET_ROWS) {
                    bool held = false;
                    for (int k = i1 + 1; k < i1 + N_FORWARD && k < n && !held; ++k) held = nodes[k].op() == GGML_OP_CONCAT && nodes[k].node->src[0] == node1.node;
                    if (held) {
                        h_add(mrs1, node1);
                        continue;
                    }
                }

                // disallow reordering of certain ops
""")
    if "fewLong" in parts:
        limit = "*((x->ne[1] + 127)/128) <= 128;"
        for name in (HOST, METAL):   # the encoder and the size of the result must agree
            src[name] = replace_once(src[name], limit, limit.replace("<= 128;", "<= 160;"))
    if "fewWindow" in parts:
        src[HOST] = replace_once(src[HOST], "        for (const auto * t : {input, rows, filter}) if (!mp_apart(m, t)) return false;\n",
                                 "        for (const auto * t : {input, rows, filter}) if ((t != input || i > c) && !mp_apart(m, t)) return false;\n")
    if audit:   # say which condition refuses the window fold
        plan = between(src[HOST], "static bool mp_more_window_plan(", "\n}\n")
        lines = plan.split("\n")
        seen = [x.replace("return false", f'return (std::fprintf(stderr, "MPTRACE NOWINDOW line %d of the plan, tokens %d\\n", {n}, int(ctx->mp_verify_width)), false)') if n > 4 else x for n, x in enumerate(lines)]
        src[HOST] = replace_once(src[HOST], plan, "\n".join(seen))
    if "fewMix" in parts:
        host = src[HOST]
        mark = "    ggml_metal_encoder_dispatch_threadgroups(enc, (args.ne01 + N_R0_Q8_0 - 1)/N_R0_Q8_0, args.ne1, 1, 32, N_SG_Q8_0, 1);\n"
        src[HOST] = replace_once(host, mark, MIX4_RUN + mark)
        src[MV] += MIX4_SHADER
    if "fewSum" in parts:
        host = src[HOST]
        trace = r'std::fprintf(stderr, "MPTRACE FEWSUM %d\n", int(out->ne[1]));' if audit else ""
        mark = "static int ggml_metal_op_encode_impl(ggml_metal_op_t ctx, int idx) {"
        host = replace_once(host, mark, SUM.replace("@TRACE@", trace) + mark)
        mark = "    if (!ctx->mp_has(ctx->mp_late, node) && (mp_more_mix_plan("
        host = replace_once(host, mark, """    if (!ctx->mp_has(ctx->mp_late, node) && mp_few_sum_plan(ctx, idx)) return 1;
    if (node->op == GGML_OP_ADD && ctx->mp_has(ctx->mp_late, node->src[0]) && ctx->mp_has(ctx->mp_late, node->src[1])) { mp_few_sum_run(ctx, node); return 1; }
""" + mark)
        src[HOST] = host
        src[NORM] += SUM_SHADER
    keep = next((int(p.removeprefix("fewKeep")) for p in parts if p.startswith("fewKeep")), 0)
    if keep:
        text = replace_once(src[COMMON], "    // the memory ranges for the set of currently concurrent nodes\n", "    int mp_at = 0;\n    std::vector<int> mp_ends;   // the length of res at the end of every group\n    // the memory ranges for the set of currently concurrent nodes\n")
        text = replace_once(text, "            // finalize the concurrent set and begin a new one\n", "            // finalize the concurrent set and begin a new one\n            mp_ends.push_back(int(res.size()));\n")
        text = replace_once(text, "    ggml_mem_ranges_free(mrs0);\n", """    mp_ends.push_back(int(res.size()));
    mp_group.clear();
    if (mp_few) for (int k = 0; k < int(res.size()); ++k) {
        while (k >= mp_ends[mp_at]) ++mp_at;
        mp_group.insert(mp_group.end(), 1 + nodes[res[k]].fused.size(), mp_at);
    }
    ggml_mem_ranges_free(mrs0);
""")
        mark = "struct node_info {\n"
        text = replace_once(text, mark, KEEP.replace("@GROUPS@", str(keep)) + mark)
        text = replace_once(text, "#include <vector>\n", "#include <vector>\n#include <algorithm>\n#include <unordered_map>\n")
        src[COMMON] = text
        mark = "static void ggml_backend_metal_graph_optimize("
        text = replace_once(src[METAL], mark, "void mp_keep(ggml_cgraph * gf, void * user, void (*add)(void *, ggml_tensor *, ggml_tensor *));\n" + mark)
        src[METAL] = replace_once(text, "    ggml_metal_graph_optimize(ctx, cgraph);\n", "    ggml_metal_graph_optimize(ctx, cgraph);\n    mp_keep(cgraph, params->user_data, params->add_alloc_dep);\n")
    if "fewPack" in parts:
        whole = between(src[TABLE], "int ggml_metal_fusion_max(const ggml_cgraph * gf, int idx) {", "\n}\n")
        one = replace_once(whole, "int ggml_metal_fusion_max(", "// The first of these folds only.\nint mp_fusion_one(")
        src[TABLE] = replace_once(src[TABLE], whole, whole + "\n" + replace_once(one, "while (i_f < n_idxs && total < GGML_METAL_FUSION_MAX) {", "while (i_f == 0) {"))
        mark = "static std::vector<int> ggml_metal_graph_optimize_reorder("
        text = replace_once(src[COMMON], mark, "int mp_fusion_one(const ggml_cgraph * gf, int idx);\n\n" + mark)
        src[COMMON] = replace_once(text, "        const int f = ggml_metal_fusion_max(gf, i);\n", "        const int f = mp_small ? mp_fusion_one(gf, i) : ggml_metal_fusion_max(gf, i);\n")
        src[COMMON] = replace_once(src[COMMON], "    std::vector<node_info> nodes;\n", """    bool mp_small = true;
    for (int i = 0; i < n; ++i) if (gf->nodes[i]->op == GGML_OP_MUL_MAT && gf->nodes[i]->src[1]->ne[1] > 16) { mp_small = false; break; }
    std::vector<node_info> nodes;
""")
    if "fewClaim" in parts:
        mark = "struct node_info {\n"
        src[COMMON] = replace_once(src[COMMON], mark, RANGES + mark)
        host = src[HOST]
        old = between(host, "static void mp_late_wait(", "\n}\n") + between(host, "static void mp_late_done(", "\n}\n")
        host = replace_once(host, old, CLAIM)
        mark = "static bool ggml_metal_op_concurrency_add("
        src[HOST] = replace_once(host, mark, "bool mp_range_free(ggml_mem_ranges_t mrs, const ggml_tensor * t, bool write);\nvoid mp_range_claim(ggml_mem_ranges_t mrs, const ggml_tensor * t, bool write);\n" + mark)
    if "fewNorm" in parts:
        host = src[HOST]
        mark = "static int ggml_metal_op_encode_impl(ggml_metal_op_t ctx, int idx) {"
        trace = r'std::fprintf(stderr, "MPTRACE FEWNORM %d %d\n", int(out->ne[1]), int(out->ne[2]));' if audit else ""
        host = replace_once(host, mark, CODE.replace("@TRACE@", trace) + mark)
        mark = "    if (!ctx->mp_has(ctx->mp_late, node) && (mp_more_mix_plan("
        src[HOST] = replace_once(host, mark, RUN + mark)
        src[NORM] += SHADER
    if "fewQuick" in parts:
        text = replace_once(src[COMMON], "    std::vector<ggml_mem_range> ranges;\n", """    std::vector<ggml_mem_range> ranges;
    uint64_t mp_ids[2][16] = {};   // buffer ids that are read, and that are written
    static unsigned mp_bit(uint64_t pb) { return unsigned((pb*0x9E3779B97F4A7C15ull) >> 54); }
    void mp_mark(const ggml_mem_range & mr) { const unsigned b = mp_bit(mr.pb); mp_ids[mr.pt == MEM_RANGE_TYPE_DST][b/64] |= 1ull << b%64; }
    // No range of this buffer that could conflict: a read only meets writes, a write meets both.
    bool mp_none(const ggml_tensor * t, bool write) const {
        t = t->view_src ? t->view_src : t;
        const unsigned b = mp_bit(t->buffer ? (uint64_t) t->buffer : (uint64_t) t);
        return !(((mp_ids[1][b/64] | (write ? mp_ids[0][b/64] : 0)) >> b%64) & 1);
    }
""")
        text = replace_once(text, "    mrs->ranges.clear();\n", "    mrs->ranges.clear();\n    for (auto & set : mrs->mp_ids) for (auto & word : set) word = 0;\n")
        text = replace_once(text, "    mrs->ranges.push_back(mr);\n", "    mrs->ranges.push_back(mr);\n    mrs->mp_mark(mr);\n")
        for kind, write in (("src", "false"), ("dst", "true")):
            mark = f"    ggml_mem_range mr = ggml_mem_range_from_tensor_{kind}(tensor);\n\n    const bool res ="
            text = replace_once(text, mark, f"    if (mrs->mp_none(tensor, {write})) return true;\n" + mark)
        src[COMMON] = text
    if "fewBig" in parts:
        src[COMMON] = replace_once(src[COMMON], "    bool mp_few = true;\n", """    size_t mp_count = 0;
    for (const auto & n : nodes) mp_count += 1 + n.fused.size();
    bool mp_few = mp_count >= 1000;
""")
        src[COMMON] = replace_once(src[COMMON], "    bool mp_small = true;\n", "    bool mp_small = n >= 1000;\n")
    return src


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    tail = next((t for t in ("Audit", "Dump") if mode.endswith(t)), "")
    return apply(more.patch_sources(raw, "moreAll" + tail), GROUPS[mode.removesuffix(tail)], tail == "Audit")


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
