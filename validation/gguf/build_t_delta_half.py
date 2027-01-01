"""Qwen4 prompts from 256 tokens on chips with a matrix unit: the delta net in 16 bits, fast mode. Off unless MP_READ_TRY names HALF.

On top of build_t_prompt_front. Its step also writes query, key and value in 16 bits, and the block recurrence (build_t_prompt_blocks) works
on them with FP16 products. Sums and the state stay in 32 bits. On random numbers output and state differ by 5e-4 of their rms.
The 16-bit values lie behind the first @F@ tokens of the convolution's own result, whose memory is free because the other tokens
are not written in 32 bits. Those first tokens are, for the ordinary kernel that takes T % 16 tokens, and for the copies that the engine
keeps for stepping back. If anything else reads a later token, everything stays in 32 bits.
"""
from metalport.gguf.build_moe import replace_once
from .build_prefill import HOST
from .build_prefill_v2 import MATMUL
from .build_t_prompt_front import CODE as FRONT, MEMBER, SHADERS

FIRST = 32      # tokens that are also there in 32 bits
START = "struct ggml_metal_op {\n"
# Parts that are still being tried, by name. Nothing is on without the variable.
SWITCH = """static bool mp_read_try(const char * part) { static const char * parts = std::getenv("MP_READ_TRY"); return parts && std::strstr(parts, part); }
"""

CODE = """// The delta net behind a convolution, if all its inputs can come in 16 bits.
static const ggml_tensor * mp_half_plan(ggml_metal_op_t ctx, int idx, const ggml_tensor * silu, const ggml_tensor * const * out, const int64_t * head) {
    static const bool on = mp_read_try("HALF");
    const int64_t T = silu->ne[1];
    const auto * props = ggml_metal_device_get_props(ctx->dev);
    if (!on || !props->has_tensor || T < 2*@F@) return nullptr;
    const auto whole = [](const ggml_tensor * t, const ggml_tensor * r) { return mp_root(t) == r && t->data == r->data && t->ne[2] == r->ne[2] && t->ne[1] == r->ne[1] && t->nb[2] == r->nb[2]; };
    const ggml_tensor * gdn = nullptr;
    int q = 0;
    for (int i = idx + 3; i < ctx->n_nodes(); ++i) {
        const auto * m = ctx->node(i);
        if (ggml_is_empty(m) || m->op == GGML_OP_NONE || m->op == GGML_OP_VIEW || m->op == GGML_OP_RESHAPE || m->op == GGML_OP_PERMUTE || m->op == GGML_OP_TRANSPOSE) continue;
        if (!gdn && m->op == GGML_OP_GATED_DELTA_NET && m->src[2]->view_src == silu) {
            q = whole(m->src[0], out[1]);
            if (!whole(m->src[0], out[q]) || !whole(m->src[1], out[1 - q]) || !mp_delta_bytes(m) || m->src[2]->view_offs % 512 || m->src[2]->view_offs >= silu->nb[1] || m->src[2]->nb[2] != silu->nb[1]) return nullptr;
            gdn = m;
            continue;
        }
        if (m == out[0] || m == out[1] || (m->op == GGML_OP_RMS_NORM && m->src[0]->view_src == silu)) continue;
        for (const auto * s : m->src) if (s) for (const auto * r : {silu, out[0], out[1]})
            if (mp_root(s) == r && (const char *) s->data + ggml_nbytes(s) > (const char *) r->data + @F@*(r == silu ? r->nb[1] : r->nb[2])) return nullptr;
    }
    if (!gdn || !ggml_mp_scratch(ggml_metal_device_get_obj(ctx->dev), mp_delta_bytes(gdn))) return nullptr;
    auto front = mp_late_pipeline(ctx, "kernel_mp_front_half"), plan = mp_late_pipeline(ctx, "kernel_mp_half_plan"), apply = mp_late_pipeline(ctx, "kernel_mp_half_apply");
    if (!front.pipeline || !plan.pipeline || !apply.pipeline || ggml_metal_pipeline_max_theads_per_threadgroup(apply) < 64) return nullptr;
    ctx->mp_halves.push_back({gdn, silu, int(head[q]), int(head[1 - q])});
    return gdn;
}
"""

MINE = """        const ggml_metal_op::mp_half_inputs * half = nullptr;
        for (const auto & h : ctx->mp_halves) if (h.gdn == op) half = &h;
"""
EDITS = [
    ("""        auto plan = get("kernel_mp_delta_plan"), apply = get("kernel_mp_delta_apply");
""", MINE + """        auto plan = get(half ? "kernel_mp_half_plan" : "kernel_mp_delta_plan"), apply = get(half ? "kernel_mp_half_apply" : "kernel_mp_delta_apply");
"""),
    ("""            int dims[6] = {ne22 - lead, ne21, ne11, int(nb02/4), int(nb12/4), int(nb22/4)};
""", """            int dims[6] = {ne22 - lead, ne21, ne11, int(nb02/4), int(nb12/4), int(nb22/4)};
            if (half) dims[3] = dims[4] = dims[5] = int(half->silu->ne[0]);
"""),
    ("""                from.offs += size_t(lead)*(i < 3 ? op->src[i]->nb[2] : ne21*sizeof(float));
""", """                if (half && i < 3) {
                    from = ggml_metal_get_buffer_id(half->silu);
                    from.offs += @F@*half->silu->nb[1] + size_t(lead)*half->silu->nb[1]/2 + (i == 0 ? half->q*256 : i == 1 ? half->k*256 : op->src[2]->view_offs/2);
                } else
                from.offs += size_t(lead)*(i < 3 ? op->src[i]->nb[2] : ne21*sizeof(float));
"""),
    ("            ggml_metal_encoder_dispatch_threadgroups(enc, 128/16, ne21, 1, 32*2, 1, 1);\n", "            ggml_metal_encoder_dispatch_threadgroups(enc, half ? 128/32 : 128/16, ne21, 1, 32*2, 1, 1);      // 32*(16 + 128) halves take as much as 16*(16 + 128) floats\n"),
    ("    // Long prompts: the same arithmetic with eight rows per SIMD group and four sums finished at once.\n", "    for (const auto & h : ctx->mp_halves) GGML_ASSERT(h.gdn != op);\n    // Long prompts: the same arithmetic with eight rows per SIMD group and four sums finished at once.\n"),
    ("""    auto p = mp_late_pipeline(ctx, "kernel_mp_front");
""", """    const auto * half = mp_half_plan(ctx, idx, silu, out, head);
    auto p = mp_late_pipeline(ctx, half ? "kernel_mp_front_half" : "kernel_mp_front");
"""),
    ("""std::fprintf(stderr, "MP_FRONT %d %d\\n", int(T), int(heads));
""", """std::fprintf(stderr, "MP_FRONT %d %d%s\\n", int(T), int(heads), half ? " 16 bits" : "");
"""),
]

FRONT_SHADER = """
// kernel_mp_front that also writes every value in 16 bits, behind the first @F@ tokens.
kernel void kernel_mp_front_half(constant uint * dims [[buffer(0)]], constant float * form [[buffer(1)]], device const float4 * history [[buffer(2)]], device const float4 * input [[buffer(3)]],
        device const packed_float4 * filter [[buffer(4)]], device float4 * out [[buffer(5)]], device float4 * q [[buffer(6)]], device float4 * k [[buffer(7)]],
        uint2 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    const uint width = dims[0], step = dims[2], heads = dims[5], col = group.x*32 + lane, start = group.y*8;
    const bool first = group.x - dims[3] < heads, normed = first || group.x - dims[4] < heads, both = start < @F@;
    device float4 * to = first ? q + (group.x - dims[3])*32 + lane : k + (group.x - dims[4])*32 + lane;
    device half4 * small = (device half4 *) (out + @F@ul*width);
    float4 f[4];
    FOR_UNROLL (uint c = 0; c < 4; ++c) f[c] = float4(filter[4*col + c]);
    const float4x4 w = transpose(float4x4(f[0], f[1], f[2], f[3]));
    device const float4 * before = start == 0 ? history + col : input + ulong(start - 3)*step + col;
    const ulong apart = start == 0 ? width : step;
    float4 a = before[0], b = before[apart], c = before[2*apart];
    device const float4 * in = input + ulong(start)*step + col;
    FOR_UNROLL (uint i = 0; i < 8; ++i) {
        if (start + i >= dims[1]) return;
        const float4 d = in[ulong(i)*step];
        const float4 v = a*w[0] + b*w[1] + c*w[2] + d*w[3];
        a = b; b = c; c = d;
        float4 y = v/(1.0f + exp(-v));
        if (normed) y = (y*(1.0f/sqrt(simd_sum(dot(y, y))/128 + form[0])))*form[1];
        small[ulong(start + i)*width + col] = half4(y);
        if (both) { if (normed) to[ulong(start + i)*heads*32] = y; else out[ulong(start + i)*width + col] = y; }
    }
}
"""

SHADER = """
#ifdef GGML_METAL_HAS_TENSOR
kernel void kernel_mp_half_plan(constant mp_delta_args & a [[buffer(0)]], device half * q [[buffer(1)]], device half * k [[buffer(2)]],
        device const float * g [[buffer(4)]], device const float * b [[buffer(5)]], device half * out [[buffer(7)]],
        threadgroup float * KK [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    constexpr int D = 128, B = 16; using namespace mpp::tensor_ops;
    threadgroup float * QK = KK + B*B;
    const uint head = tg.y, t0 = tg.x*B; const float scale = 1.0f/sqrt((float)D);
    q += ulong(t0)*a.nq + (head%a.KH)*D; k += ulong(t0)*a.nk + (head%a.KH)*D; out += (ulong(head)*(a.T/B) + tg.x)*2*B*B;
    matmul2d<matmul2d_descriptor(B, B, D, false, true, false, matmul2d_descriptor::mode::multiply), execution_simdgroups<1>> gram;
    auto tk = tensor(k, dextents<int, 2>(D, B), array<int, 2>({1, a.nk})); auto tq = tensor(q, dextents<int, 2>(D, B), array<int, 2>({1, a.nq}));
    auto c = gram.template get_destination_cooperative_tensor<decltype(tk), decltype(tk), float>();
    gram.run(tk, tk, c); c.store(tensor(KK, dextents<int, 2>(B, B))); gram.run(tq, tk, c); c.store(tensor(QK, dextents<int, 2>(B, B)));
    simdgroup_barrier(mem_flags::mem_threadgroup);
    float gain[B]; for (int t = 0; t < B; ++t) gain[t] = exp(g[head + (t0 + t)*a.H]);
    for (int j = lane; j < B; j += 32) {
        float x[B];
        for (int t = 0; t < B; ++t) {
            float sum = t == j, d = 1;
            for (int u = t - 1; u >= j; --u) { d *= gain[u + 1]; sum -= (d*KK[t*B + u])*x[u]; }
            x[t] = t < j ? 0.f : sum*b[head + (t0 + t)*a.H];
            float y = 0; d = 1;
            for (int u = t; u >= j; --u) { y += (d*QK[t*B + u])*x[u]; d *= gain[u]; }
            out[B*B + t*B + j] = half(y*scale);
        }
        float all = 1; for (int t = B - 1; t >= 0; --t) { out[t*B + j] = half(x[t]*all); all *= gain[t]; }
    }
}
kernel void kernel_mp_half_apply(constant mp_delta_args & a [[buffer(0)]], device half * q [[buffer(1)]], device half * k [[buffer(2)]],
        device const half * v [[buffer(3)]], device const float * g [[buffer(4)]], device float * state [[buffer(6)]], device half * pre [[buffer(7)]],
        device float * dst [[buffer(8)]], threadgroup half * X [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]]) {
    constexpr int D = 128, B = 16, R = 32, S = 2; using namespace mpp::tensor_ops;
    threadgroup half * local = X + R*B;
    const uint head = tg.y, row = tg.x*R;
    state += (head*D + row)*D; q += (head%a.KH)*D; k += (head%a.KH)*D; v += head*D + row; dst += head*D + row; pre += ulong(head)*(a.T/B)*2*B*B;
    const float scale = 1.0f/sqrt((float)D);
    matmul2d<matmul2d_descriptor(B, R, static_cast<int>(dynamic_extent), false, true, false, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<S>> look;
    matmul2d<matmul2d_descriptor(R, D, B, true, false, false, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<S>> put;
    auto tX = tensor(X, dextents<int, 2>(B, R)), tZ = tensor(X, dextents<int, 2>(R, B)), tL = tensor(local, dextents<int, 2>(D, R));
    auto shape = tensor(k, dextents<int, 2>(D, B), array<int, 2>({1, a.nk}));
    auto A = put.template get_destination_cooperative_tensor<decltype(tZ), decltype(shape), float>();
    FOR_UNROLL (ushort i = 0; i < A.get_capacity(); ++i) if (A.is_valid_element(i)) { auto p = A.get_multidimensional_index(i); const float s = state[p[1]*D + p[0]]; A[i] = s; local[p[1]*D + p[0]] = half(s); }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int t0 = 0; t0 < a.T; t0 += B, pre += 2*B*B) {
        auto tk = tensor(k + ulong(t0)*a.nk, dextents<int, 2>(D, B), array<int, 2>({1, a.nk})); auto tq = tensor(q + ulong(t0)*a.nq, dextents<int, 2>(D, B), array<int, 2>({1, a.nq}));
        auto tU = tensor(pre, dextents<int, 2>(B, B)), tM = tensor(pre + B*B, dextents<int, 2>(B, B));
        float gain[B], all = 1; FOR_UNROLL (int t = 0; t < B; ++t) { all *= exp(g[head + (t0 + t)*a.H]); gain[t] = all; }
        auto p = look.template get_destination_cooperative_tensor<decltype(tk), decltype(tL), float>(); auto y = look.template get_destination_cooperative_tensor<decltype(tk), decltype(tL), float>();
        FOR_UNROLL (ushort i = 0; i < p.get_capacity(); ++i) if (p.is_valid_element(i)) { p[i] = 0; y[i] = 0; }
        look.run(tk, tL, p); look.run(tq, tL, y);
        FOR_UNROLL (ushort i = 0; i < p.get_capacity(); ++i) if (p.is_valid_element(i)) {
            auto at = p.get_multidimensional_index(i);
            X[at[0]*B + at[1]] = half(v[ulong(t0 + at[1])*a.nv + at[0]] - p[i]*gain[at[1]]); y[i] *= gain[at[1]]*scale; p[i] = 0;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        look.run(tM, tX, y); look.run(tU, tX, p);
        y.store(tensor(dst + ulong(t0)*a.H*D, dextents<int, 2>(R, B), array<int, 2>({1, a.H*D})));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        FOR_UNROLL (ushort i = 0; i < p.get_capacity(); ++i) if (p.is_valid_element(i)) { auto at = p.get_multidimensional_index(i); X[at[1]*R + at[0]] = half(p[i]); }
        FOR_UNROLL (ushort i = 0; i < A.get_capacity(); ++i) if (A.is_valid_element(i)) A[i] *= all;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        put.run(tZ, tk, A);
        FOR_UNROLL (ushort i = 0; i < A.get_capacity(); ++i) if (A.is_valid_element(i)) { auto at = A.get_multidimensional_index(i); local[at[1]*D + at[0]] = half(A[i]); }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    A.store(tensor(state, dextents<int, 2>(D, R)));
}
#endif
"""


def fill(text):
    return text.replace("@F@", str(FIRST))


def apply(src):
    """After build_t_prompt_front.apply."""
    host = src[HOST]
    if SWITCH not in host:
        host = replace_once(host, START, SWITCH + START)
    for old, new in EDITS:
        host = replace_once(host, old, fill(new))
    host = replace_once(host, MEMBER, "    struct mp_half_inputs { const ggml_tensor * gdn, * silu; int q, k; };\n    std::vector<mp_half_inputs> mp_halves;     // delta nets whose inputs are there in 16 bits\n" + MEMBER)
    first = FRONT[:FRONT.index("static bool mp_front_run")]
    host = replace_once(host, first, fill(CODE) + first)
    return {**src, HOST: host, SHADERS: src[SHADERS] + fill(FRONT_SHADER), MATMUL: src[MATMUL] + SHADER}
