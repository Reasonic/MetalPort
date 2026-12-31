"""draftConv: each convolution of a DFlash2 draft as one kernel. Changes the last bits of the draft's scores, so other guesses are possible, never another answer.

llama.cpp builds a convolution over the tokens of a block from about ten operations: copy the coefficients, repeat them for their 16 columns, add the
fixed ones, copy them for each of two taps, move the rows by one token, multiply twice, add. A draft has four of them in every layer. Each is little
work, but most wait for the one before, and the GPU runs empty in between. Here the last operation does all of it, together with a residual if one is
added next: out[n] = (d0[n] + b0)*x[n] + (d1[n] + b1)*x[n-1] + residual[n].

The operations before it are skipped. That is only right if nobody else reads them and if the inputs still hold their values at the end, because
ggml may give their memory to a later result. The plan checks both for each convolution. Coefficients that would be overwritten are kept in the memory
of a skipped node; any other doubt leaves the convolution alone. MP_DRAFT_CONV=0 turns it off.
"""
from . import build_t_draft_top as top
from .build_moe import replace_once
from .build_prefill import HOST
from .build_prefill_v2 import MATMUL

KERNEL = r"""
struct mp_conv_args { int K, G, N, residual, step; };
// One thread per column, from the last token to the first, so the result may take the place of x.
kernel void kernel_mp_draft_conv(constant mp_conv_args & a [[buffer(0)]], device const float * x [[buffer(1)]], device const float * more [[buffer(2)]], device const float * base [[buffer(3)]],
        device const float * residual [[buffer(4)]], device float * out [[buffer(5)]], uint i [[thread_position_in_grid]]) {
    const float b0 = base[i], b1 = base[a.K + i];
    more += i/(a.K/a.G);
    float now = x[(a.N - 1)*(long) a.K + i];
    for (int n = a.N - 1; n >= 0; --n) {
        const long row = n*(long) a.K + i;
        const float before = n ? x[row - a.K] : 0;
        const float v = (more[n*(long) a.step] + b0)*now + (n ? (more[n*(long) a.step + a.G] + b1)*before : 0);
        out[row] = a.residual ? v + residual[row] : v;
        now = before;
    }
}
kernel void kernel_mp_draft_keep(constant mp_conv_args & a [[buffer(0)]], device const float * more [[buffer(1)]], device float * out [[buffer(2)]], uint2 at [[thread_position_in_grid]]) {
    if (int(at.x) < 2*a.G) out[at.y*2*a.G + at.x] = more[at.y*(long) a.step + at.x];
}
"""
STATE = """    // Convolutions of a draft that one kernel computes, by the node that holds the result, and the nodes it makes needless.
    struct mp_conv { const ggml_tensor * out, * x, * more, * base, * residual, * keep; int nodes; };      // keep: a needless node whose memory holds the coefficients
    std::vector<mp_conv> mp_convs;
    std::vector<const ggml_tensor *> mp_conv_skip;
    bool mp_conv_planned = false;
"""
LATE = "    std::vector<const ggml_tensor *> mp_late;     // skipped nodes\n"
CODE = r"""static const ggml_tensor * mp_same_data(const ggml_tensor * t) {      // through reshapes
    while (t && t->op == GGML_OP_RESHAPE) t = t->src[0];
    return t;
}
static void mp_conv_plan(ggml_metal_op_t ctx) {
    static const char * off = std::getenv("MP_DRAFT_CONV");
    ctx->mp_conv_planned = true;
    if (!ctx->use_fusion() || (off && !std::strcmp(off, "0"))) return;
    std::map<const ggml_tensor *, int> place;
    for (int i = 0; i < ctx->n_nodes(); ++i) place[ctx->node(i)] = i;
    const auto one = [&](const ggml_tensor * t, ggml_op op) { const auto it = t && t->op == op ? place.find(t) : place.end(); return it != place.end() && ctx->mp_private(it->second, 1); };
    for (int i = 0; i < ctx->n_nodes(); ++i) {
        const auto * out = ctx->node(i);
        if (out->op != GGML_OP_ADD || out->type != GGML_TYPE_F32 || !ggml_is_matrix(out) || !ggml_is_contiguous(out) || !one(out->src[0], GGML_OP_MUL) || !one(out->src[1], GGML_OP_MUL)) continue;
        const int64_t K = out->ne[0], N = out->ne[1];
        const auto * now = out->src[0], * then = out->src[1], * x = mp_same_data(now->src[1]), * pad = mp_same_data(then->src[1]);
        if (N < 2 || K % 256 || !x || !one(pad, GGML_OP_PAD) || ggml_nelements(x) != K*N || !ggml_is_contiguous(x) || x->type != GGML_TYPE_F32) continue;
        // The rows before: a view of all but the last, moved down by one.
        const auto * rows = pad->src[0];
        if (!rows || rows->op != GGML_OP_VIEW || rows->data != x->data || rows->ne[0] != K || rows->ne[1] != N - 1 || rows->ne[2] != 1 || rows->nb[1] != size_t(4*K) || pad->ne[1] != N || pad->ne[2] != 1 ||
            ggml_get_op_params_i32(pad, 2) != 1 || ggml_get_op_params_i32(pad, 0) || ggml_get_op_params_i32(pad, 1) || ggml_get_op_params_i32(pad, 3)) continue;
        // Both weights are copies of parts of one sum.
        const auto * a = mp_same_data(now->src[0]), * b = mp_same_data(then->src[0]);
        if (!one(a, GGML_OP_CONT) || !one(b, GGML_OP_CONT)) continue;
        const auto * va = a->src[0], * vb = b->src[0];
        if (va->op != GGML_OP_VIEW || vb->op != GGML_OP_VIEW || va->src[0] != vb->src[0]) continue;
        const auto * sum = va->src[0];
        const auto at = place.find(sum);
        if (at == place.end() || sum->op != GGML_OP_ADD || sum->ne[2] != 2 || sum->ne[3] != N || sum->ne[0]*sum->ne[1] != K || !ggml_is_contiguous(sum) || !ctx->mp_private(at->second, 2) ||
            va->data != sum->data || (const char *) vb->data != (const char *) sum->data + sum->nb[2] || va->nb[3] != sum->nb[3] || vb->nb[3] != sum->nb[3]) continue;
        const int64_t G = sum->ne[1];
        const auto * wide = sum->src[0], * base = sum->src[1];
        if (!one(wide, GGML_OP_REPEAT) || base->type != GGML_TYPE_F32 || ggml_nelements(base) != 2*K || !ggml_is_contiguous(base)) continue;
        const auto * copy = mp_same_data(wide->src[0]);
        if (!one(copy, GGML_OP_CONT) || wide->src[0]->ne[0] != 1 || wide->src[0]->ne[1] != G || wide->src[0]->ne[2] != 2) continue;
        const auto * more = copy->src[0];
        if (more->op != GGML_OP_VIEW || more->type != GGML_TYPE_F32 || more->ne[0] != G || more->ne[1] != 2 || more->ne[2] != N || more->nb[1] != size_t(4*G) || more->nb[2] != size_t(16*G)) continue;
        std::vector<const ggml_tensor *> skip = {now, then, pad, a, b, sum, wide, copy};
        // A residual that is added next.
        ggml_metal_op::mp_conv c = {out, x, more, base, nullptr, nullptr, 1};
        const auto * next = i + 1 < ctx->n_nodes() ? ctx->node(i + 1) : nullptr;
        if (next && next->op == GGML_OP_ADD && ctx->mp_private(i, 1) && (next->src[0] == out || next->src[1] == out) && next->src[0] != next->src[1]) {
            const auto * r = next->src[next->src[0] == out];
            if (ggml_are_same_shape(r, out) && ggml_is_contiguous(r) && r->type == GGML_TYPE_F32) { c.residual = r; c.out = next; c.nodes = 2; }
        }
        // Inputs must keep their values up to here. The result may lie exactly on x or on the residual.
        const auto whole = [](const ggml_tensor * t) { return t->view_src ? t->view_src : t; };
        const auto made = [&](const ggml_tensor * t) { const auto it = place.find(t); return it == place.end() ? -1 : it->second; };
        const auto kept = [&](const ggml_tensor * t, int from, int to) {
            for (int j = from; j < to; ++j)
                if (std::find(skip.begin(), skip.end(), ctx->node(j)) == skip.end() && std::find(ctx->mp_conv_skip.begin(), ctx->mp_conv_skip.end(), ctx->node(j)) == ctx->mp_conv_skip.end() && !mp_apart(ctx->node(j), t)) return false;
            return true;
        };
        const auto same = [&](const ggml_tensor * t) { return t->data == c.out->data || mp_apart(c.out, t); };
        const auto * source = whole(more);
        if (!same(x) || (c.residual && !same(c.residual)) || !mp_apart(c.out, base) || !kept(x, made(x) + 1, i) || (c.residual && !kept(c.residual, made(c.residual) + 1, i))) continue;
        if (!mp_apart(c.out, source) || !kept(source, made(source) + 1, i)) {
            for (const auto * k : {b, a}) {
                const int at = made(k);
                if (!c.keep && mp_apart(c.out, k) && mp_apart(k, source) && mp_apart(k, x) && (!c.residual || mp_apart(k, c.residual)) && kept(source, made(source) + 1, at) && kept(k, at + 1, i)) c.keep = k;
            }
            if (!c.keep) continue;
        }
        ctx->mp_conv_skip.insert(ctx->mp_conv_skip.end(), skip.begin(), skip.end());
        c.out = out;
        ctx->mp_convs.push_back(c);
    }
}
static int mp_conv_encode(ggml_metal_op_t ctx, int idx) {
    if (!ctx->mp_conv_planned) mp_conv_plan(ctx);
    if (ctx->mp_convs.empty()) return 0;
    const auto * node = ctx->node(idx);
    for (const auto & c : ctx->mp_convs) {
        if (c.keep != node) continue;
        struct { int K, G, N, residual, step; } args = {int(c.x->ne[0]), int(c.more->ne[0]), int(c.more->ne[2]), 0, int(c.more->nb[2]/4)};
        auto enc = ctx->enc;
        ggml_metal_op_concurrency_reset(ctx);
        ggml_metal_encoder_set_pipeline(enc, mp_late_pipeline(ctx, "kernel_mp_draft_keep"));
        ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(c.more), 1);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(node), 2);
        ggml_metal_encoder_dispatch_threadgroups(enc, (2*args.G + 63)/64, args.N, 1, 64, 1, 1);
        ggml_metal_op_concurrency_reset(ctx);
        return 1;
    }
    if (std::find(ctx->mp_conv_skip.begin(), ctx->mp_conv_skip.end(), node) != ctx->mp_conv_skip.end()) return 1;
    for (const auto & c : ctx->mp_convs) {
        if (c.out != node) continue;
        const auto * out = ctx->node(idx + c.nodes - 1);
        struct { int K, G, N, residual, step; } args = {int(out->ne[0]), int(c.more->ne[0]), int(out->ne[1]), c.residual != nullptr, c.keep ? 2*int(c.more->ne[0]) : int(c.more->nb[2]/4)};
        auto enc = ctx->enc;
        ggml_metal_op_concurrency_reset(ctx);
        ggml_metal_encoder_set_pipeline(enc, mp_late_pipeline(ctx, "kernel_mp_draft_conv"));
        ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(c.x), 1);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(c.keep ? c.keep : c.more), 2);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(c.base), 3);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(c.residual ? c.residual : c.x), 4);
        ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(out), 5);
        const int wide = 256;
        ggml_metal_encoder_dispatch_threadgroups(enc, (args.K + wide - 1)/wide, 1, 1, wide, 1, 1);
        ggml_metal_op_concurrency_reset(ctx);
        return c.nodes;
    }
    return 0;
}
"""


def apply(src):
    src = {**src, MATMUL: src[MATMUL] + KERNEL}
    host = replace_once(src[HOST], LATE, STATE + LATE)
    mark = "int ggml_metal_op_encode(ggml_metal_op_t ctx, int idx) {\n"
    host = replace_once(host, mark, CODE + mark)
    mark = "    int res = ggml_metal_op_encode_impl(ctx, idx);\n"
    src[HOST] = "#include <map>\n" + replace_once(host, mark, "    int res = mp_conv_encode(ctx, idx);\n    if (!res) res = ggml_metal_op_encode_impl(ctx, idx);\n")
    return top.apply(src)
