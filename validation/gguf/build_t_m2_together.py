"""m2Together: less waiting and copying between the products of a long Muse prompt, for chips without a GPU matrix unit. On top of build_t_unit_share.

1. Products of the same input. mp_m2_encode wrote the input again for each product, and each waited for the last SIMD group of the one before. Now
   neighbours with the same input (up and gate, or q, k, v and the gate of the attention) are prepared together and calculated side by side. Same bits.
2. SwiGLU in one step, as build_t_unit_share does on the M5. NOT bit-exact. The Neural Engine and the processor cores return whole sums. They became
   32-bit results of up and gate, then a SwiGLU result, and the next product read that to round it: 330 MB for 1,024 tokens and a layer. Now one
   kernel goes from the sums to the SwiGLU result in 16 bits. Only a product that mp_m2_encode shares with the other workers may read them.
MP_M2_NO=GROUP,GLU turns them off.
"""
from . import build_t_unit_share as unit
from .build_moe import replace_once
from .build_prefill import HOST
from .build_prefill_v2 import MATMUL

KERNEL = r"""
// SwiGLU of two products straight from the sums of the other workers. The parts for the large columns take turns: both at once would not fit in the registers.
kernel void kernel_mp_unit_glu(constant mp_share_args & a [[buffer(0)]], device const half * apart_up [[buffer(1)]], device const half * apart_gate [[buffer(2)]],
        device const half * large [[buffer(3)]], device const float2 * steps [[buffer(4)]], device const float * scales_up [[buffer(5)]], device const float * scales_gate [[buffer(6)]],
        device const half * sums_up [[buffer(7)]], device const half * sums_gate [[buffer(8)]], device half * dst [[buffer(9)]],
        constant int & pitch [[buffer(10)]], threadgroup float * few [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const int ra = tg.y*32, rb = tg.x*64, most = a.unused;
    large += ulong(rb)*most;
    for (short part = 0; part < 2; ++part) {
        device const half * apart = (part ? apart_gate : apart_up) + ulong(ra)*most;
        simdgroup_float8x8 sum[32];
        FOR_UNROLL (short i = 0; i < 32; ++i) sum[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
        for (int k = 0; k < most; k += 8) {
            simdgroup_half8x8 ws[4], xs[8];
            FOR_UNROLL (short i = 0; i < 4; ++i) simdgroup_load(ws[i], apart + i*8*most + k, most, 0, true);
            FOR_UNROLL (short i = 0; i < 8; ++i) simdgroup_load(xs[i], large + i*8*most + k, most, 0, false);
            FOR_UNROLL (short i = 0; i < 32; ++i) simdgroup_multiply_accumulate(sum[i], xs[i/4], ws[i%4], sum[i]);
        }
        FOR_UNROLL (short i = 0; i < 32; ++i) simdgroup_store(sum[i], few + part*2048 + 8*(i%4) + 256*(i/4), 32, 0, false);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // A lane has four neighbouring rows of the weights for eight tokens, so every access is a vector.
    const float4 su = ((device const float4 *) (scales_up + ra))[lane%8], sg = ((device const float4 *) (scales_gate + ra))[lane%8];
    for (short t = lane/8; t < 64; t += 4) {
        const ulong token = rb + t;
        if (int(token) >= a.N) break;
        const float2 step = steps[token];
        const float4 u = (float4(((device const half4 *) (sums_up + token*a.M + ra))[lane%8])*32768*step.x + ((threadgroup const float4 *) (few + 32*t))[lane%8]*step.y)*su;
        const float4 g = (float4(((device const half4 *) (sums_gate + token*a.M + ra))[lane%8])*32768*step.x + ((threadgroup const float4 *) (few + 2048 + 32*t))[lane%8]*step.y)*sg;
        ((device half4 *) (dst + token*pitch + ra))[lane%8] = half4(clamp(g/(1 + exp(-g))*u, -65000.f, 65000.f));
    }
}
// kernel_mp_m2_inputs for 16-bit inputs.
kernel void kernel_mp_m2_inputs_thin(constant mp_m2_args & a [[buffer(0)]], device const half4 * x [[buffer(1)]], device half4 * out [[buffer(2)]], uint2 at [[thread_position_in_grid]]) {
    const uint kb = at.x, n = at.y;
    const bool live = int(n) < a.N;
    device const half4 * from = x + ulong(live ? n : 0)*(a.K/4) + 2*kb;
    device half4 * to = out + ulong(n/64)*(16*a.K) + kb*128 + (n%64)*2;
    to[0] = live ? from[0] : half4(0);
    to[1] = live ? from[1] : half4(0);
}
"""
SHARES = r"""// Will mp_m2_encode calculate this product, and share it?
struct mp_m2_state { int left = 0; ggml_metal_buffer_id inputs = {nullptr, 0}; };
enum { MP_M2_ALL, MP_M2_PREPARE, MP_M2_PRODUCT, MP_M2_ASK };
static int mp_m2_encode_part(ggml_metal_op_t ctx, int idx, int part, mp_m2_state & state);
static bool mp_m2_shares(ggml_metal_op_t ctx, int idx) {
    const auto * op = ctx->node(idx);
    mp_m2_state none;
    mp_share_area area = {};
    if (!mp_m2_chip(ggml_metal_device_get_props(ctx->dev)) || !mp_m2_part(ctx->dev, "PROMPT") || !mp_m2_part(ctx->dev, "GLU") || !mp_pair_ready() || !mp_compact_fits(op) || mp_m2_encode_part(ctx, idx, MP_M2_ASK, none) != 1 ||
        !mp_share_open(ctx->enc, int(op->src[0]->ne[0]), int(op->src[0]->ne[1]), int(op->src[1]->ne[1]), mp_share_pieces(ctx, op), &area) || area.alone) return false;
    for (const char * name : {"kernel_mp_unit_glu", "kernel_mp_unit_glu_rest", "kernel_mp_m2_inputs_thin"}) if (!mp_late_pipeline(ctx, name).pipeline) return false;
    return true;
}
static bool mp_m2_thin(const ggml_tensor * x) { return mp_share_all.graph == mp_pair_graph() && mp_share_all.thin == x; }
"""
GROUP = r"""// Neighbours with the same input: all are prepared, then all are calculated. Returns the number of nodes, or 0.
static int mp_m2_encode(ggml_metal_op_t ctx, int idx) {
    mp_m2_state states[4];
    const auto * first = ctx->node(idx);
    int count = 0;
    if (mp_m2_chip(ggml_metal_device_get_props(ctx->dev)) && mp_m2_part(ctx->dev, "GROUP")) for (; count < 4 && idx + count < ctx->n_nodes(); ++count) {
        const auto * op = ctx->node(idx + count);
        if (op->op != GGML_OP_MUL_MAT || op->src[1] != first->src[1] || !(op->flags & GGML_TENSOR_FLAG_COMPUTE) || ctx->mp_has(ctx->mp_late, op) || ggml_get_src_scale(op, 0) || mp_m2_encode_part(ctx, idx + count, MP_M2_ASK, states[0]) != 1) break;
    }
    if (count < 2) return mp_m2_encode_part(ctx, idx, MP_M2_ALL, states[0]);
    mp_nodes_wait(ctx, idx, count);
    for (int i = 0; i < count; ++i) {
        if (i) { states[i].inputs = states[i - 1].inputs; mp_share_note(ctx->node(idx + i)->src[0]->name); }
        mp_m2_encode_part(ctx, idx + i, MP_M2_PREPARE, states[i]);
    }
    ggml_metal_encoder_memory_barrier(ctx->enc);
    for (int i = 0; i < count; ++i) mp_m2_encode_part(ctx, idx + i, MP_M2_PRODUCT, states[i]);
    return count;
}
"""


def shared(name):
    """A kernel of build_t_unit_share that needs no matrix unit."""
    text = unit.KERNELS[unit.KERNELS.index(f"kernel void {name}("):]
    return text[:text.index("\n}\n") + 3]


def apply(src):
    src = dict(src)
    names = "unit_glu_rest", "apart_sizes_thin", "apart_peaks_thin", "apart_inputs_thin"
    src[MATMUL] += "#ifndef GGML_METAL_HAS_TENSOR" + KERNEL + "".join(shared("kernel_mp_" + name) for name in names) + "#endif\n"
    text = src[HOST]
    mark = "// SwiGLU of the two products that are under way, if only the next product reads the result.\n"
    text = replace_once(text, mark, SHARES + mark)
    text = replace_once(text, "    if (!u.tiles || !g.tiles || u.a.inputs", "    if (!(u.tiles && g.tiles) && !(u.small && g.small)) return 0;\n    if (u.a.inputs")
    text = replace_once(text, "next->src[1] != op || !mp_tiles_fit(next) || !mp_muse_takes(next) || !mp_share_open(", "next->src[1] != op || !(u.tiles ? mp_tiles_fit(next) && mp_muse_takes(next) : mp_m2_shares(ctx, reader)) || !mp_share_open(")
    text = replace_once(text, "{v.a.sums, 0}, {w.a.sums, 0}, to}, (v.N + 63)/64, v.a.rows/32, 32);", "{v.a.sums, 0}, {w.a.sums, 0}, to}, (v.N + 63)/64, v.a.rows/32, 32, v.tiles ? 0 : 2*64*32*4);")
    text = replace_once(text, 'auto inputs = mp_late_pipeline(ctx, "kernel_mp_m2_inputs"), weights', 'auto inputs = mp_late_pipeline(ctx, mp_m2_thin(x) ? "kernel_mp_m2_inputs_thin" : "kernel_mp_m2_inputs"), weights')
    old = '        if (const int done = mp_m2_part(ctx->dev, "PROMPT") ? mp_m2_encode(ctx, idx) : 0) return done;\n'
    text = replace_once(text, old, old + '        if (mp_m2_chip(ggml_metal_device_get_props(ctx->dev)) && mp_m2_thin(op->src[1])) GGML_ABORT("a 16-bit input for a kernel of 32 bits");\n')
    text = replace_once(text, "    const ggml_tensor * next = nullptr;\n    for (int i = idx + 1;", "    const ggml_tensor * next = nullptr;\n    int reader = 0;\n    for (int i = idx + 1;")
    text = replace_once(text, "if (src == op) next = ctx->node(i);\n    }\n    mp_share_area area", "if (src == op) next = ctx->node(reader = i);\n    }\n    mp_share_area area")
    # One product in two parts.
    start = "static int mp_m2_encode(ggml_metal_op_t ctx, int idx) {"
    first = text.index(start)
    last = text.index("\n}\n", first) + 3
    code = replace_once(text[first:last], start, "static int mp_m2_encode_part(ggml_metal_op_t ctx, int idx, int part, mp_m2_state & state) {")
    code = replace_once(code, """    if (pair) {
        args.M = mp_share_begin(ctx, op);
        if (!args.M) return 1;
    }
""", """    if (part == MP_M2_ASK) return add ? 2 : 1;
    if (pair) {
        args.M = part == MP_M2_PRODUCT ? state.left : mp_share_begin(ctx, op);
        state.left = args.M;
        if (!args.M) return 1;
    }
""")
    code = replace_once(code, "    half.offs += size_t(2)*args.K*args.M;\n", "    half.offs += size_t(2)*args.K*args.M;\n    const bool there = state.inputs.metal;      // written for a neighbour\n    if (there) half = state.inputs;\n    state.inputs = half;\n    if (part != MP_M2_PRODUCT) {\n")
    code = replace_once(code, "    ggml_metal_encoder_dispatch_threadgroups(enc, args.K/256, stripes*8, 1, 32, 8, 1);", "    if (!there) ggml_metal_encoder_dispatch_threadgroups(enc, args.K/256, stripes*8, 1, 32, 8, 1);")
    code = replace_once(code, "dispatch_threadgroups(enc, args.K/256, args.M/8, 1, 16, 1, 1);\n    ggml_metal_encoder_memory_barrier(enc);\n", "dispatch_threadgroups(enc, args.K/256, args.M/8, 1, 16, 1, 1);\n    if (part == MP_M2_PREPARE) return 1;\n    ggml_metal_encoder_memory_barrier(enc);\n    }\n")
    src[HOST] = text[:first] + code + GROUP + text[last:]
    return src
