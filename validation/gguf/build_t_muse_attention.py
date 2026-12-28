"""Optional attention for long prompts on the matrix unit of M5, for models whose query heads share keys and values.

  museAttn        musePairWalk and the path below
  museWideAttn    museWide and the path below
  "Audit" at the end adds one MPTRACE SHARE line for each attention that uses it.

NOT bit-exact, and NOT run on a GPU yet. It stays off until MP_ATTN_SHARE=1 is set.

Muse has 32 query heads and 2 key heads, so 16 query heads read the same keys and values. The stock kernel handles 32
queries of one head at a time and reads 512 bytes of keys and values for every 8,192 multiplications. At the speed
calculated for an M5 Max that is about the speed of its memory. This kernel handles 32 queries of two neighbouring heads
together, so each read serves twice as many multiplications. It takes 32 keys at a time instead of 64, because 64 rows
of queries, scores and probabilities must fit into 32 KB of threadgroup memory. The sums are therefore added in another
order.
"""
from . import build_t_muse as muse
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_prefill_v2 import MATMUL

BASES = {"museAttn": "musePairWalk", "museWideAttn": "museWide"}
MODES = tuple(BASES) + tuple(m + "Audit" for m in BASES)
HASHES = muse.HASHES

KERNEL = r"""
#ifdef GGML_METAL_HAS_TENSOR
// Attention of 32 queries of H neighbouring heads that read the same keys and values.
template<short H>
kernel void kernel_mp_shared_attention(constant ggml_metal_kargs_flash_attn_ext & a [[buffer(0)]],
        device const char * q [[buffer(1)]], device const char * k [[buffer(2)]], device const char * v [[buffer(3)]],
        device const char * mask [[buffer(4)]], device const char * blocks [[buffer(6)]], device float * dst [[buffer(7)]],
        threadgroup char * memory [[threadgroup(0)]], uint3 tg [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]], ushort group [[simdgroup_index_in_threadgroup]]) {
    using mpp::tensor_ops::matmul2d;
    using mpp::tensor_ops::matmul2d_descriptor;
    constexpr short D = 128, Q = 32, C = 32, R = H*Q, GROUPS = 8, MINE = R/GROUPS;
    const int first = tg.x*Q, head = tg.y*H;
    threadgroup half  * queries = (threadgroup half *) memory;            // R x D
    threadgroup float * scores  = (threadgroup float *) (queries + R*D);  // R x C
    threadgroup half  * parts   = (threadgroup half *) (scores + R*C);    // R x C
    threadgroup float * scale   = (threadgroup float *) (parts + R*C);    // R
    threadgroup int   * moved   = (threadgroup int *) (scale + R);        // last step in which a row's top score moved

    const int shared = head/(a.ne02/a.ne_12_2);
    k += shared*a.nb12;
    v += shared*a.nb22;
    blocks += first/Q*(a.ne11/64);

    for (int i = group*32 + lane; i < R*D/4; i += GROUPS*32) {
        const int r = i/(D/4), n = first + r%Q;
        float4 x = 0;
        if (n < a.ne01) x = ((device const float4 *) (q + n*a.nb01 + (head + r/Q)*a.nb02))[i%(D/4)];
        ((threadgroup half4 *) queries)[i] = half4(x*a.scale);
    }
    float top[MINE], sum[MINE];
    FOR_UNROLL (short i = 0; i < MINE; ++i) { top[i] = -FLT_MAX/2; sum[i] = 0; }
    if (group == 0 && lane == 0) *moved = 0;

    matmul2d<matmul2d_descriptor(R, C, D, false, true, false, matmul2d_descriptor::mode::multiply), execution_simdgroups<GROUPS>> score;
    matmul2d<matmul2d_descriptor(R, D, C, false, false, false, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<GROUPS>> gather;
    auto tq = tensor(queries, dextents<int, 2>(D, R));
    auto ts = tensor(scores,  dextents<int, 2>(C, R));
    auto tp = tensor(parts,   dextents<int, 2>(C, R));
    auto shape = tensor((device half *) v, dextents<int, 2>(D, C), array<int, 2>({1, a.ns20}));
    auto out = gather.template get_destination_cooperative_tensor<decltype(tp), decltype(shape), float>();
    FOR_UNROLL (ushort i = 0; i < out.get_capacity(); ++i) if (out.is_valid_element(i)) out[i] = 0;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (int c = 0, step = 1; c < a.ne11; c += C, ++step) {
        const char use = blocks[c/64];      // 0: all masked, 2: nothing masked
        if (use == 0) continue;
        auto tk = tensor((device half *) (k + ulong(c)*a.nb11), dextents<int, 2>(D, C), array<int, 2>({1, a.ns10}));
        score.run(tq, tk, ts);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        FOR_UNROLL (short i = 0; i < MINE; ++i) {
            const short r = i*GROUPS + group;
            const int n = first + r%Q;
            float s = scores[r*C + lane];
            if (use != 2 && n < a.ne31) s += float(((device const half *) (mask + n*a.nb31))[c + lane]);
            const float now = simd_max(max(s, top[i]));
            float shrink = 1;
            // The reference score moves only when exp could leave the range of half.
            if (now > top[i] + 8) {
                shrink = exp(top[i] - now);
                top[i] = now;
                if (lane == 0) *moved = step;
            }
            const half p = half(exp(s - top[i]));
            parts[r*C + lane] = p;
            sum[i] = sum[i]*shrink + simd_sum(float(p));
            if (lane == 0) scale[r] = shrink;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (*moved == step) FOR_UNROLL (ushort i = 0; i < out.get_capacity(); ++i)
            if (out.is_valid_element(i)) out[i] *= scale[out.get_multidimensional_index(i)[1]];
        auto tv = tensor((device half *) (v + ulong(c)*a.nb21), dextents<int, 2>(D, C), array<int, 2>({1, a.ns20}));
        gather.run(tp, tv, out);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    FOR_UNROLL (short i = 0; i < MINE; ++i) if (lane == 0) scale[i*GROUPS + group] = sum[i] == 0 ? 0 : 1/sum[i];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    FOR_UNROLL (ushort i = 0; i < out.get_capacity(); ++i) if (out.is_valid_element(i)) {
        auto at = out.get_multidimensional_index(i);
        const int r = at[1], n = first + r%Q;
        if (n < a.ne01) dst[(ulong(n)*a.ne1 + head + r/Q)*D + at[0]] = out[i]*scale[r];
    }
}
typedef decltype(kernel_mp_shared_attention<2>) mp_shared_attention_t;
template [[host_name("kernel_mp_shared_attention_1")]] kernel mp_shared_attention_t kernel_mp_shared_attention<1>;
template [[host_name("kernel_mp_shared_attention_2")]] kernel mp_shared_attention_t kernel_mp_shared_attention<2>;
#endif
"""
MEMORY = 64*128*2 + 64*32*(4 + 2) + 64*4 + 16

FUNCTION = "int ggml_metal_op_flash_attn_ext(ggml_metal_op_t ctx, int idx) {"
CHECK = """// Two neighbouring heads with the same keys, values and mask, 16-bit keys of size 128.
static bool mp_share_fits(const ggml_tensor * op, ggml_type type) {
    static const bool on = [] { const char * text = std::getenv("MP_ATTN_SHARE"); return text && std::strcmp(text, "1") == 0; }();
    const auto * q = op->src[0], * k = op->src[1], * v = op->src[2], * m = op->src[3];
    float bias, cap;
    std::memcpy(&bias, (const int32_t *) op->op_params + 1, 4);
    std::memcpy(&cap, (const int32_t *) op->op_params + 2, 4);
    return on && type == GGML_TYPE_F16 && m && !op->src[4] && !op->src[5] && bias == 0 && cap == 0 && q->ne[0] == 128 && k->ne[0] == 128 &&
        v->ne[0] == 128 && q->ne[3] == 1 && k->ne[3] == 1 && m->ne[2] == 1 && m->ne[3] == 1 && m->ne[0] == k->ne[1] &&
        k->ne[1] % 64 == 0 && q->ne[2] % k->ne[2] == 0 && q->ne[2]/k->ne[2] % 2 == 0;
}

"""
ANCHOR = """        GGML_ASSERT(nsg*32 <= ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
        GGML_ASSERT(smem <= props_dev->max_theadgroup_memory_size);
"""
SELECT = """        ggml_metal_pipeline_with_params mp_shared = {};
        if (mp_share_fits(op, kv_type) && props_dev->max_theadgroup_memory_size >= @MEMORY@) mp_shared = mp_late_pipeline(ctx, "kernel_mp_shared_attention_2");
        if (mp_shared.pipeline && ggml_metal_pipeline_max_theads_per_threadgroup(mp_shared) >= 256) {
            ggml_metal_encoder_set_pipeline(enc, mp_shared);
            ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
            ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
            ggml_metal_encoder_set_buffer  (enc, bid_k,    2);
            ggml_metal_encoder_set_buffer  (enc, bid_v,    3);
            ggml_metal_encoder_set_buffer  (enc, bid_src3, 4);
            ggml_metal_encoder_set_buffer  (enc, bid_blk,  6);
            ggml_metal_encoder_set_buffer  (enc, bid_dst,  7);
            ggml_metal_encoder_set_threadgroup_memory_size(enc, @MEMORY@, 0);
            ggml_metal_encoder_dispatch_threadgroups(enc, (ne01 + 31)/32, ne02/2, 1, 32, 8, 1);
            @TRACE@
            return 1;
        }

"""


def share(src, audit=False):
    src[MATMUL] += KERNEL
    trace = r'std::fprintf(stderr, "MPTRACE SHARE %d %d %d\n", int(ne01), int(ne11), int(ne02));' if audit else ""
    host = replace_once(src[HOST], FUNCTION, CHECK + FUNCTION)
    select = SELECT.replace("@MEMORY@", str(MEMORY)).replace("            @TRACE@\n", f"            {trace}\n" if trace else "")
    src[HOST] = replace_once(host, ANCHOR, select + ANCHOR)
    return src


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    return share(muse.patch_sources(raw, BASES[mode.removesuffix("Audit")]), mode.endswith("Audit"))


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
