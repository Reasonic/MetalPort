"""Exact: fewer waits in draft checks. Built on every earlier exact prompt change.

A check of a few tokens is limited by the number of times the GPU has to wait between kernels,
not by arithmetic. These parts remove waits:
moreRange: two memory ranges that only touch no longer count as overlapping.
moreOrder: the graph optimizer looks past operations it may not move, so the shared expert runs beside the routed ones.
moreMix: the low-rank stream projection writes scaled and activated values itself.
moreGate: sum, softplus and product of the recurrent decay in one kernel.
moreWindow: history rows, joined window, cache update, convolution and both key and query norms in one kernel.
moreNorm: the gated output norm also runs when its output reuses the memory of the gate.
Products and sums keep the rounding of separate nodes. If any check fails, the ordinary nodes run.
moreBest is OPTIONAL and not exact: the same parts on top of build_t_prompt_best (INT8 and window attention).
"""
from . import build_t_prompt_best as best
from . import build_t_prompt_short as short
from . import build_t_prompt_stage as stage
from .build_fusion_v5 import NORM, SSM
from .build_moe import build_variants, replace_once
from .build_prefill import HOST

COMMON, MATVEC = "ggml-metal-common.cpp", "kernels/mul_mv.metal"
HASHES = {**best.HASHES, **short.HASHES, COMMON: "b556954e9745a12b3581ac7557d49072a753c250bd15294dfbaa65cfbd868516"}
PARTS = ("moreRange", "moreOrder", "moreMix", "moreGate", "moreWindow", "moreNorm")
GROUPS = {"moreBase": (), "moreAll": PARTS, "moreWait": PARTS[:2], "moreFold": PARTS[2:]}
MODES = tuple(m + a for m in PARTS + tuple(GROUPS) for a in ("", "Audit")) + ("moreAllDump", "moreBest", "moreBestAudit")

MIX = r"""
// Q8_0 projection of a few tokens, SCALE and SILU. The scaled tail stays readable for the stream weights.
static bool mp_more_mix_plan(ggml_metal_op_t ctx, int idx) {
    const auto * mm = ctx->node(idx);
    if (!ctx->use_fusion() || mm->op != GGML_OP_MUL_MAT || mm->src[0]->type != GGML_TYPE_Q8_0 || !ggml_is_matrix(mm) || !ggml_is_matrix(mm->src[0]) ||
        mm->ne[0] < 64 || mm->ne[0] > 4096 || mm->view_src || !ctx->mp_private(idx, 1)) return false;
    const auto * w = mm->src[0], * x = mm->src[1];
    const int64_t T = mm->ne[1];
    if (T != 1 && (T > 8 || T != ctx->mp_verify_width)) return false;
    if (x->type != GGML_TYPE_F32 || x->nb[0] != 4 || !ggml_is_matrix(x) || !ggml_is_contiguous(w) || w->ne[0] % 1024 || uintptr_t(x->data) % 16 || x->nb[1] % 16 ||
        ggml_get_src_scale(mm, 0) || ggml_get_op_params_i32(mm, 1) == GGML_HINT_SRC0_IS_HADAMARD) return false;
    const int last = std::min(ctx->n_nodes(), idx + 64);
    int at = -1;
    for (int i = idx + 1; i < last && at < 0; ++i) if (ctx->node(i)->src[0] == mm) at = i;
    if (at < 0) return false;
    const auto * scale = ctx->node(at);
    if (scale->op != GGML_OP_SCALE || scale->view_src || !mp_plain(scale) || ggml_get_op_params_f32(scale, 0) != 0.25f || ggml_get_op_params_f32(scale, 1) != 0.0f ||
        !ggml_are_same_shape(scale, mm) || !ctx->mp_private(at, 2)) return false;
    for (int i = at + 1; i < last; ++i) {
        const auto * out = ctx->node(i), * view = out->src[0];
        if (!view || view->view_src != scale) continue;
        if (mp_is_unary(out, GGML_UNARY_OP_SILU) && view->view_offs == 0 && view->ne[0] < scale->ne[0] && view->ne[1] == T && view->nb[1] == scale->nb[1] &&
            ggml_is_matrix(view) && mp_plain(out) && ggml_are_same_shape(out, view) && mp_apart(out, x) && mp_apart(out, scale) && mp_apart(scale, x) &&
            mp_kept(ctx, idx, i, x) && mp_kept(ctx, at, i, scale) && mp_late_pipeline(ctx, "kernel_mp_more_mix").pipeline) {
            ctx->mp_late.push_back(mm);
            ctx->mp_late.push_back(scale);
            return true;
        }
        return false;
    }
    return false;
}
static void mp_more_mix_run(ggml_metal_op_t ctx, const ggml_tensor * out) {
    const auto * scale = out->src[0]->view_src, * mm = scale->src[0], * w = mm->src[0], * x = mm->src[1];
    mp_late_wait(ctx, {mm, scale, out});
    ggml_metal_kargs_mul_mv args = {};
    args.ne00 = int(w->ne[0]); args.ne01 = int(w->ne[1]); args.nb01 = w->nb[1]; args.nb11 = x->nb[1];
    args.ne0 = int(mm->ne[0]); args.ne1 = int(mm->ne[1]);
    int first = int(out->ne[0]);
    auto enc = ctx->enc;
    ggml_metal_encoder_set_pipeline(enc, mp_late_pipeline(ctx, "kernel_mp_more_mix"));
    ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(w), 1);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(x), 2);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(scale), 3);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(out), 4);
    ggml_metal_encoder_set_bytes(enc, &first, sizeof(first), 5);
    ggml_metal_encoder_set_threadgroup_memory_size(enc, 32*sizeof(float)*N_R0_Q8_0, 0);
    ggml_metal_encoder_dispatch_threadgroups(enc, (args.ne01 + N_R0_Q8_0 - 1)/N_R0_Q8_0, args.ne1, 1, 32, N_SG_Q8_0, 1);
    mp_late_done(ctx, {mm, scale, out});
    @TRACE@
}
"""
MIX_RUN = r"""    if (mp_is_unary(node, GGML_UNARY_OP_SILU) && node->src[0]->view_src && node->src[0]->view_src->op == GGML_OP_SCALE &&
        ctx->mp_has(ctx->mp_late, node->src[0]->view_src) && ctx->mp_has(ctx->mp_late, node->src[0]->view_src->src[0])) { mp_more_mix_run(ctx, node); return 1; }
"""

GATE = r"""
// ADD [32, T] + [32], SOFTPLUS, MUL [32].
static bool mp_more_gate_plan(ggml_metal_op_t ctx, int idx) {
    const auto * add = ctx->node(idx);
    if (!ctx->use_fusion() || add->op != GGML_OP_ADD || !ggml_is_matrix(add) || add->ne[0] % 4 || add->ne[0] > 4096 || add->ne[1] > 16 || !ctx->mp_private(idx, 1)) return false;
    const auto * x = add->src[0], * bias = add->src[1];
    const auto row = [&](const ggml_tensor * t) { return mp_plain(t) && t->ne[0] == add->ne[0] && ggml_nrows(t) == 1; };
    if (!row(bias) || x->type != GGML_TYPE_F32 || !ggml_are_same_shape(x, add) || x->nb[0] != 4 || x->nb[1] % 16 || uintptr_t(x->data) % 16 || !x->data) return false;
    const int last = std::min(ctx->n_nodes(), idx + 64);
    int soft = -1, at = -1;
    for (int i = idx + 1; i < last && at < 0; ++i) {
        const auto * n = ctx->node(i);
        if (soft < 0 && n->src[0] == add) { if (!mp_is_unary(n, GGML_UNARY_OP_SOFTPLUS)) return false; soft = i; }
        else if (soft >= 0 && n->src[0] == ctx->node(soft)) { if (n->op != GGML_OP_MUL) return false; at = i; }
    }
    if (at < 0 || !ctx->mp_private(soft, 1)) return false;
    const auto * out = ctx->node(at), * factor = out->src[1];
    if (!row(factor) || !mp_plain(out) || !ggml_are_same_shape(out, add) || !mp_apart(out, x) || !mp_apart(out, bias) || !mp_apart(out, factor) ||
        !mp_kept(ctx, idx, at, x) || !mp_late_pipeline(ctx, "kernel_mp_more_decay").pipeline) return false;
    ctx->mp_late.push_back(add);
    ctx->mp_late.push_back(ctx->node(soft));
    return true;
}
static void mp_more_gate_run(ggml_metal_op_t ctx, const ggml_tensor * out) {
    const auto * soft = out->src[0], * add = soft->src[0];
    mp_late_wait(ctx, {add, soft, out});
    uint32_t dims[4] = {uint32_t(out->ne[0]/4), uint32_t(out->ne[1]), uint32_t(add->src[0]->nb[1]/16), 0};
    auto enc = ctx->enc;
    ggml_metal_encoder_set_pipeline(enc, mp_late_pipeline(ctx, "kernel_mp_more_decay"));
    ggml_metal_encoder_set_bytes(enc, dims, sizeof(dims), 0);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(add->src[0]), 1);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(add->src[1]), 2);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(out->src[1]), 3);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(out), 4);
    ggml_metal_encoder_dispatch_threadgroups(enc, (dims[0]*dims[1] + 31)/32, 1, 1, 32, 1, 1);
    mp_late_done(ctx, {add, soft, out});
    @TRACE@
}
"""
GATE_RUN = r"""    if (node->op == GGML_OP_MUL && mp_is_unary(node->src[0], GGML_UNARY_OP_SOFTPLUS) && ctx->mp_has(ctx->mp_late, node->src[0])) { mp_more_gate_run(ctx, node); return 1; }
"""

STATE = r"""
    struct mp_window { const ggml_tensor * hist, * cat, * cpy, * silu, * filter, * q, * k; };
    std::vector<mp_window> mp_windows;   // keyed by the last node, k
"""
ROOT = r"""
#ifndef MP_NOTE
#define MP_NOTE(t) (void) (t)   // build_t_prompt_proof records folded nodes here
#endif
static const ggml_tensor * mp_root(const ggml_tensor * t) { while (t && t->view_src) t = t->view_src; return t; }
"""
WINDOW = r"""
// GET_ROWS of three history rows, CONCAT with the new rows, a copy back into the cache, the convolution, and the norms of q and k.
static bool mp_more_window_plan(ggml_metal_op_t ctx, int idx) {
    const auto * hist = ctx->node(idx);
    if (!ctx->use_fusion() || hist->op != GGML_OP_GET_ROWS || hist->type != GGML_TYPE_F32 || hist->ne[1] != 3 || !ggml_is_matrix(hist) || hist->ne[0] < 256 || hist->ne[0] % 128 ||
        hist->ne[0] > 65536 || !ctx->mp_private(idx, 1)) return false;
    const auto * past = hist->src[0], * rows = hist->src[1];
    const int64_t C = hist->ne[0];
    if (past->type != GGML_TYPE_F32 || !ggml_is_matrix(past) || !ggml_is_contiguous(past) || rows->type != GGML_TYPE_I32 || !ggml_is_contiguous(rows) || ggml_nelements(rows) != 3) return false;
    const int last = std::min(ctx->n_nodes(), idx + 160);
    int c = -1, copy = -1, at = -1, first = -1, end = -1;
    for (int i = idx + 1; i < last && end < 0; ++i) {
        const auto * n = ctx->node(i), * x = n->src[0];
        if (c < 0) { if (n->op == GGML_OP_CONCAT && x == hist) c = i; }
        else if (n->op == GGML_OP_CPY && x->op == GGML_OP_VIEW && x->view_src == ctx->node(c) && copy < 0) copy = i;
        else if (n->op == GGML_OP_CONT && x->op == GGML_OP_TRANSPOSE && x->src[0] == ctx->node(c) && at < 0) at = i;
        else if (at >= 0 && at + 2 < i && n->op == GGML_OP_RMS_NORM && x->view_src == ctx->node(at + 2)) { if (first < 0) first = i; else end = i; }
    }
    if (end < 0 || copy < 0 || end + 1 >= ctx->n_nodes() || !ctx->mp_private(c, 2)) return false;
    const auto * cat = ctx->node(c), * input = cat->src[1], * cpy = ctx->node(copy), * view = cpy->src[0], * silu = ctx->node(at + 2);
    const int64_t T = input->ne[1];
    if (ggml_get_op_params_i32(cat, 0) != 1 || cat->view_src || cat->type != GGML_TYPE_F32 || !ggml_is_matrix(cat) || !ggml_is_contiguous(cat) || cat->ne[0] != C || T < 1 || T > 8 ||
        input->type != GGML_TYPE_F32 || !ggml_is_matrix(input) || input->nb[0] != 4 || input->nb[1] % 16 || input->ne[0] != C || !input->data || uintptr_t(input->data) % 16) return false;
    int n = 1;
    const auto * fusion = ctx->can_fuse(at, GGML_METAL_FUSION_FULL, &n);
    if (!fusion || n != 3 || (ggml_metal_fusion_get_id(fusion) != GGML_METAL_FUSION_MP_REPLAY_CONV && ggml_metal_fusion_get_id(fusion) != GGML_METAL_FUSION_MP_REPLAY_FOLD) ||
        !mp_is_unary(silu, GGML_UNARY_OP_SILU)) return false;
    const auto * turned = ctx->mp_view_between(c, at, cat, GGML_OP_TRANSPOSE), * filter = ctx->node(at + 1)->src[1];
    if (!turned || turned != ctx->node(at)->src[0] || turned->data != cat->data || turned->nb[0] != cat->nb[1] ||
        ctx->mp_view_between(c, copy, cat, GGML_OP_VIEW) != view || silu->ne[0] != C || silu->ne[1] != T || !mp_plain(silu) || !mp_plain(filter)) return false;
    // The cache rows that are written must line up with the rows that are read: every thread owns whole columns.
    const size_t row = size_t(C)*4;
    const int64_t shift = (const char *) cpy->data - (const char *) past->data;
    if (cpy->type != GGML_TYPE_F32 || view->type != GGML_TYPE_F32 || !ggml_is_contiguous(cpy) || !ggml_is_matrix(cpy) || cpy->ne[0] != C || !ggml_is_contiguous(view) || view->ne[0] != C ||
        !ggml_are_same_shape(cpy, view) || view->view_offs % row || view->view_offs/row + view->ne[1] > size_t(T + 3) || mp_root(cpy) != mp_root(past) || shift % int64_t(row) ||
        !mp_plain(past) || uintptr_t(cpy->data) % 16) return false;
    const ggml_tensor * norm[2] = {ctx->node(first), ctx->node(end)}, * out[2] = {ctx->node(first + 1), ctx->node(end + 1)};
    for (int j = 0; j < 2; ++j) {
        const auto * x = norm[j]->src[0];
        const auto * f = ctx->can_fuse(j ? end : first, GGML_METAL_FUSION_FULL, &n);
        if (!f || n != 2 || ggml_metal_fusion_get_id(f) != GGML_METAL_FUSION_NORM_SCALE || out[j]->op != GGML_OP_SCALE || !mp_plain(out[j]) || !ggml_are_same_shape(x, out[j]) ||
            x->ne[0] != 128 || x->nb[0] != 4 || x->nb[1] != 512 || x->nb[2] != row || x->ne[2] != T || x->ne[3] != 1 || x->view_offs % 512 || x->view_offs + x->ne[1]*512 > row) return false;
    }
    if (ggml_get_op_params_f32(norm[0], 0) != ggml_get_op_params_f32(norm[1], 0) || ggml_get_op_params_f32(out[0], 0) != ggml_get_op_params_f32(out[1], 0)) return false;
    // Nobody else may read what is skipped or written late.
    const auto part = [&](int i) { return i == idx || i == c || i == copy || (i >= at && i < at + 3) || i == first || i == first + 1 || i == end || i == end + 1; };
    for (int i = idx + 1; i < end; ++i) {
        const auto * m = ctx->node(i);
        if (part(i)) continue;
        for (const auto * s : m->src) if (s) {
            const auto * r = mp_root(s);
            if (r == hist || r == cat || r == silu || r == out[0] || r == mp_root(past)) return false;
        }
        if (mp_root(m) == mp_root(past)) return false;
        for (const auto * t : {input, rows, filter}) if (!mp_apart(m, t)) return false;
    }
    for (const auto * t : {silu, out[0], out[1]}) {
        for (const auto * s : {input, rows, filter, past, cpy}) if (!mp_apart(t, s)) return false;
        for (const auto * s : {silu, out[0], out[1]}) if (s != t && !mp_apart(t, s)) return false;
    }
    auto p = mp_late_pipeline(ctx, "kernel_mp_more_window");
    if (!p.pipeline || ggml_metal_pipeline_max_theads_per_threadgroup(p) < 32) return false;
    for (int i : {idx, c, copy, at, at + 1, at + 2, first, first + 1, end}) ctx->mp_late.push_back(ctx->node(i));
    ctx->mp_windows.push_back({hist, cat, cpy, silu, filter, out[0], out[1]});
    return true;
}
static bool mp_more_window_run(ggml_metal_op_t ctx, const ggml_tensor * last) {
    for (const auto & w : ctx->mp_windows) if (w.k == last) {
        mp_late_wait(ctx, {w.hist, w.cat, w.cpy, w.silu, w.q, w.k});
        const auto * input = w.cat->src[1], * view = w.cpy->src[0], * qx = w.q->src[0]->src[0], * kx = w.k->src[0]->src[0];
        const uint32_t C = uint32_t(w.hist->ne[0]);
        uint32_t dims[8] = {C, uint32_t(input->ne[1]), uint32_t(input->nb[1]/16), uint32_t(view->ne[1]), uint32_t(view->view_offs/(size_t(C)*4)),
                            uint32_t(qx->view_offs/512), uint32_t(kx->view_offs/512), uint32_t(qx->ne[1])};
        GGML_ASSERT(qx->ne[1] == kx->ne[1]);
        float form[2] = {ggml_get_op_params_f32(w.q->src[0], 0), ggml_get_op_params_f32(w.q, 0)};
        auto enc = ctx->enc;
        ggml_metal_encoder_set_pipeline(enc, mp_late_pipeline(ctx, "kernel_mp_more_window"));
        ggml_metal_encoder_set_bytes(enc, dims, sizeof(dims), 0);
        ggml_metal_encoder_set_bytes(enc, form, sizeof(form), 1);
        const ggml_tensor * buffers[] = {w.hist->src[0], w.hist->src[1], input, w.filter, w.cpy, w.silu, w.q, w.k};
        for (int i = 0; i < 8; ++i) ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(buffers[i]), 2 + i);
        ggml_metal_encoder_set_threadgroup_memory_size(enc, 8*32*16, 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, C/128, 1, 1, 32, 1, 1);
        mp_late_done(ctx, {w.hist, w.cat, w.cpy, w.silu, w.q, w.k});
        for (const auto * t : {w.silu->src[0]->src[0], w.silu->src[0], w.q->src[0], w.k->src[0]}) { MP_NOTE(t); }
        const auto * out = w.silu;
        @TRACE@
        return true;
    }
    return false;
}
"""
WINDOW_RUN = "    if (node->op == GGML_OP_SCALE && !ctx->mp_windows.empty() && mp_more_window_run(ctx, node)) return 1;\n"

MIX_SHADER = r"""
// kernel_mul_mv_q8_0_f32 with the scale and SILU of its result. Scaling by a quarter is exact.
kernel void kernel_mp_more_mix(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const char * src1,
        device float * scaled,
        device float * active,
        constant int & split,
        threadgroup float * shmem [[threadgroup(0)]],
        uint3  tgpig[[threadgroup_position_in_grid]],
        ushort tiisg[[thread_index_in_simdgroup]],
        ushort sgitg[[simdgroup_index_in_threadgroup]]) {
    constexpr short NR0 = N_R0_Q8_0, NSG = N_SG_Q8_0, NW = N_SIMDWIDTH, NQ = 8;
    const int nb = args.ne00/QK8_0;
    const int r0 = tgpig.x*NR0;
    device const float * y = (device const float *) (src1 + tgpig.y*args.nb11);
    device const block_q8_0 * ax[NR0];
    FOR_UNROLL (short row = 0; row < NR0; ++row) ax[row] = (device const block_q8_0 *) (src0 + (r0 + row)*args.nb01);
    float sumf[NR0] = { 0.f };
    const short ix = tiisg/(NW/NQ);
    const short il = tiisg%(NW/NQ);
    const int ib0 = sgitg*NQ + ix;
    float yl[NQ];
    device const float * yb = y + ib0*QK8_0 + il*NQ;
    for (int ib = ib0; ib < nb; ib += NSG*NQ) {
        for (short i = 0; i < NQ; ++i) yl[i] = yb[i];
        for (short row = 0; row < NR0; row++) {
            if (r0 + row >= args.ne01) break;
            device const int8_t * qs = ax[row][ib].qs + il*NQ;
            float sumq = 0.f;
            FOR_UNROLL (short i = 0; i < NQ; ++i) sumq += qs[i] * yl[i];
            sumf[row] += sumq*ax[row][ib].d;
        }
        yb += NSG*NQ*QK8_0;
    }
    for (short row = 0; row < NR0; ++row) {
        if (sgitg == 0) shmem[NW*row + tiisg] = 0.0f;
        sumf[row] = simd_sum(sumf[row]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short row = 0; row < NR0; ++row) if (tiisg == 0) shmem[NW*row + sgitg] = sumf[row];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short row = 0; row < NR0 && r0 + row < args.ne01; ++row) {
        const float total = simd_sum(shmem[NW*row + tiisg]);
        if (tiisg == 0 && sgitg == 0) {
            const int c = r0 + row;
            float x;
            {
#pragma METAL fp math_mode(safe)
                x = 0.25f*total;
            }
            if (c < split) active[ulong(tgpig.y)*split + c] = x / (1 + exp(-x));
            else scaled[ulong(tgpig.y)*args.ne0 + c] = x;
        }
    }
}
"""
GATE_SHADER = r"""
template <typename T>
inline T mp_more_log1p(T x) {
    const T y = x / (T(2.0f) + x);
    const T y2 = y * y;
    T p = T(1.0f / 13.0f);
    p = p * y2 + T(1.0f / 11.0f);
    p = p * y2 + T(1.0f / 9.0f);
    p = p * y2 + T(1.0f / 7.0f);
    p = p * y2 + T(1.0f / 5.0f);
    p = p * y2 + T(1.0f / 3.0f);
    p = p * y2 + T(1.0f);
    const T s = T(2.0f) * y * p;
    const T l = precise::log(T(1.0f) + x);
    const auto in_series = (x >= T(-0.5f)) & (x <= T(1.0f));
    const auto tiny = fabs(x) < T(2.5e-38f);
    const T r = select(l, s, in_series);
    return select(r, x, tiny);
}
// Sum, softplus as in kernel_unary, and product, each rounded like its own node.
kernel void kernel_mp_more_decay(constant uint4 & dims, device const float4 * alpha, device const float4 * bias, device const float4 * factor,
        device float4 * out, uint pos [[thread_position_in_grid]]) {
    if (pos >= dims.x*dims.y) return;
    const uint row = pos/dims.x, col = pos%dims.x;
    float4 x;
    {
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
        x = alpha[ulong(row)*dims.z + col] + bias[col];
    }
    const float4 soft = select(mp_more_log1p(precise::exp(x)), x, x > float4(20.0f));
    {
#pragma METAL fp math_mode(safe)
#pragma METAL fp contract(off)
        out[pos] = soft*factor[col];
    }
}
"""
WINDOW_SHADER = r"""
// One SIMD group owns 128 channels, one lane four of them. A lane reads all its rows before it writes any,
// so the cache can be read and updated here. The norms start from stored values, like separate kernels.
kernel void kernel_mp_more_window(
        constant uint * dims,            // channels, tokens, input stride, cache rows, first cache row, first q head, first k head, heads
        constant float * form,           // eps, scale
        device const uint4 * past,
        device const int * rows,
        device const uint4 * input,
        device const packed_float4 * filter,
        device uint4 * cache,
        device float4 * out,
        device float4 * q,
        device float4 * k,
        threadgroup float4 * kept [[threadgroup(0)]],
        uint group [[threadgroup_position_in_grid]],
        uint lane [[thread_index_in_simdgroup]]) {
    const uint width = dims[0]/4, T = dims[1], col = group*32 + lane;
    uint4 bits[11];
    FOR_UNROLL (uint j = 0; j < 3; ++j) bits[j] = past[ulong(rows[j])*width + col];
    for (uint j = 0; j < T; ++j) bits[3 + j] = input[ulong(j)*dims[2] + col];
    for (uint j = 0; j < dims[3]; ++j) cache[ulong(j)*width + col] = bits[dims[4] + j];
    float4 weights[4];
    FOR_UNROLL (uint c = 0; c < 4; ++c) weights[c] = float4(filter[4*col + c]);
    for (uint t = 0; t < T; ++t) {
        float4 value;
        FOR_UNROLL (uint c = 0; c < 4; ++c) {
            const float4 window = as_type<float4>(uint4(bits[t][c], bits[t + 1][c], bits[t + 2][c], bits[t + 3][c]));
            const float v = dot(window, weights[c]);
            value[c] = v/(1.0f + exp(-v));
        }
        kept[t*32 + lane] = value;
        out[ulong(t)*width + col] = value;
    }
    const bool query = group >= dims[5] && group < dims[5] + dims[7], key = group >= dims[6] && group < dims[6] + dims[7];
    if (!query && !key) return;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint t = 0; t < T; ++t) {
        const float4 x = kept[t*32 + lane];
        const float partial = simd_sum(dot(x, x));
        const float total = simd_sum(lane == 0 ? partial : 0.0f);
        const float inv = 1.0f/sqrt(total/128.0f + form[0]);
        const float4 y = (x*inv)*form[1];
        if (query) q[ulong(t*dims[7] + group - dims[5])*32 + lane] = y;
        else       k[ulong(t*dims[7] + group - dims[6])*32 + lane] = y;
    }
}
"""
NORM_SHADER = r"""
// kernel_mp_norm_gate128 for a few tokens. A lane reads its place in every row before it writes any,
// so the output may share whole rows with the gate.
kernel void kernel_mp_norm_gate_rows(
        constant float & eps,
        constant uint4 & layout,
        device const float4 * x,
        device const float4 * gamma,
        device const float4 * gate,
        device float4 * out,
        uint head [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]]) {
    const ulong at = ulong(head)*32 + lane;
    float4 value[8], z[8];
    for (uint t = 0; t < layout.z; ++t) {
        value[t] = x[ulong(t)*layout.x + at];
        z[t] = gate[ulong(t)*layout.y + at];
    }
    for (uint t = 0; t < layout.z; ++t) {
        const float partial = simd_sum(dot(value[t], value[t]));
        const float total = simd_sum(lane == 0 ? partial : 0.0f);
        const float inv = 1.0f/sqrt(total/128.0f + eps);
        const float4 weighted = (value[t]*inv)*gamma[lane];
        const float4 activation = 1 / (1 + exp(-z[t]));
        {
#pragma METAL fp math_mode(safe)
            out[ulong(t)*layout.x + at] = weighted*activation;
        }
    }
}
"""


def order(text):
    """Look past operations that may not move, instead of stopping there. They still block every node that depends on them.
    Only for graphs of a few tokens: a prompt chunk got 1.4% slower, its kernels fill the GPU and only compete for memory."""
    text = replace_once(text, "static std::vector<int> ggml_metal_graph_optimize_reorder(const std::vector<node_info> & nodes) {\n", """static std::vector<int> ggml_metal_graph_optimize_reorder(const std::vector<node_info> & nodes) {
    bool mp_few = true;
    for (const auto & n : nodes) if (n.node->op == GGML_OP_MUL_MAT && n.node->src[1]->ne[1] > 16) { mp_few = false; break; }
""")
    text = replace_once(text, """                if (!h_safe(node1.op())) {
                    break;
                }""", """                if (!h_safe(node1.op())) {
                    if (!mp_few) break;
                    h_add(mrs1, node1);
                    continue;
                }""")
    return text


def apply(src, parts, audit):
    say = lambda text: f'std::fprintf(stderr, "MPTRACE {text} %d %d\\n", int(out->ne[0]), int(out->ne[1]));' if audit else ""
    # Skipped nodes are at most 160 nodes back, so there is no need to search the whole list for every node.
    if parts:
        src[HOST] = replace_once(src[HOST], "        return std::find(set.begin(), set.end(), t) != set.end();", "        return std::find(set.end() - std::min<size_t>(set.size(), 256), set.end(), t) != set.end();")
        # The residual update also stands in for the skipped scale node, so the barrier logic must know it.
        src[HOST] = replace_once(src[HOST], "    if (open) ggml_metal_op_concurrency_add(ctx, open);", "    if (open) { ggml_metal_op_concurrency_add(ctx, open); ggml_metal_op_concurrency_add(ctx, update->src[2]); }")
    if "moreRange" in parts:
        src[COMMON] = replace_once(src[COMMON], "if (mr.p0 < cmp.p1 && mr.p1 >= cmp.p0) {", "if (mr.p0 < cmp.p1 && mr.p1 > cmp.p0) {")
    if "moreOrder" in parts:
        src[COMMON] = order(src[COMMON])
    host, code, plans, runs = src[HOST], "", [], ""
    if "moreWindow" in parts:
        host = replace_once(host, "    std::vector<const ggml_tensor *> mp_late; ", STATE + "    std::vector<const ggml_tensor *> mp_late; ")
        code += ROOT
    if "moreMix" in parts:
        code += MIX.replace("@TRACE@", say("MOREMIX"))
        plans.append("mp_more_mix_plan(ctx, idx)")
        runs += MIX_RUN
        src[MATVEC] += MIX_SHADER
    if "moreGate" in parts:
        code += GATE.replace("@TRACE@", say("MOREGATE"))
        plans.append("mp_more_gate_plan(ctx, idx)")
        runs += GATE_RUN
        src[NORM] += GATE_SHADER
    if "moreWindow" in parts:
        code += WINDOW.replace("@TRACE@", say("MOREWINDOW"))
        plans.append("mp_more_window_plan(ctx, idx)")
        runs += WINDOW_RUN
        src[SSM] += WINDOW_SHADER
    if plans:
        mark = "static int ggml_metal_op_encode_impl(ggml_metal_op_t ctx, int idx) {"
        host = replace_once(host, mark, code + mark)
        mark = "    if (!ctx->mp_has(ctx->mp_late, node)) { mp_short_stream_plan("
        host = replace_once(host, mark, "    if (!ctx->mp_has(ctx->mp_late, node) && (" + " || ".join(plans) + ")) return 1;\n    if (ctx->mp_has(ctx->mp_late, node)) return 1;\n" + runs + mark)
    if "moreNorm" in parts:
        host = replace_once(host, "    return mp_apart(gamma, out) && mp_apart(z, out) && (x->data == out->data || mp_apart(x, out));", """    if (!mp_apart(gamma, out) || (x->data != out->data && !mp_apart(x, out))) return false;
    const size_t row = size_t(out->ne[1])*512;
    return mp_apart(z, out) || (out->ne[2] <= 8 && z->nb[2] % row == 0 && ((const char *) z->data - (const char *) out->data) % int64_t(row) == 0);""")
        host = replace_once(host, '    ggml_metal_encoder_set_pipeline(ctx->enc, mp_late_pipeline(ctx, "kernel_mp_norm_gate128"));\n',
                            '    const bool few = out->ne[2] <= 8;\n    ggml_metal_encoder_set_pipeline(ctx->enc, mp_late_pipeline(ctx, few ? "kernel_mp_norm_gate_rows" : "kernel_mp_norm_gate128"));\n')
        host = replace_once(host, "    uint32_t layout[2] = { uint32_t(out->ne[1])*32, uint32_t(z->nb[2]/16) };", "    uint32_t layout[4] = { uint32_t(out->ne[1])*32, uint32_t(z->nb[2]/16), uint32_t(out->ne[2]), 0 };")
        host = replace_once(host, "    ggml_metal_encoder_dispatch_threadgroups(ctx->enc, out->ne[1], out->ne[2], 1, 32, 1, 1);\n    for (const auto * t : {norm, scaled, sig, out})",
                            "    ggml_metal_encoder_dispatch_threadgroups(ctx->enc, out->ne[1], few ? 1 : out->ne[2], 1, 32, 1, 1);\n    for (const auto * t : {norm, scaled, sig, out})")
        src[NORM] += NORM_SHADER
    src[HOST] = host
    return src


# Diagnosis only: nodes and waits per graph, and every node with its memory.
DUMP = short.DUMP.replace(r'"%s\\n"', r'"%s\n"')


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
    if name == "moreBest":
        return apply({**raw, **best.patch_sources({f: raw[f] for f in best.HASHES}, "bestPrompt" + ("Audit" if audit else ""))}, PARTS, audit)
    src = {**raw, **stage.patch_sources({f: raw[f] for f in stage.HASHES}, "promptAll" + ("Audit" if audit else ""))}
    short.apply(src, short.PARTS, audit)
    return apply(src, GROUPS.get(name, (name,)), audit)


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
