"""attnFew: attention of a few new tokens over a long stored text, 4 to 19 rows at a time. NOT bit-exact, fast mode only.

Drafted tokens are checked 8 at a time. Stock's kernel for few rows multiplies every row with every stored key on its own, and its kernel for
many rows gives each head one group of 128 threads, too few to fill the GPU. Here a SIMD group takes 8 rows of one head and every 16th block of 32
stored tokens, and both products use 8x8 matrices. It keeps the running maximum and sum of its softmax, and a second kernel joins the 16 parts.
Blocks that no row may see are skipped, as in stock.
Heads of 128 values, FP16 keys and values, with a mask, from 512 stored tokens on. Only with MP_M2_UNIT=1. MP_M2_NO=ATTN turns it off.

Measured on an M4 Max with 32 GPU cores and macOS 26.5 on random values shaped like Muse's: 52 layers, 8 rows, 4,096 stored tokens:
  one group of 8 SIMD groups for each head   7.9 ms
  8 / 16 / 32 parts and a second kernel      7.5 / 4.7 / 5.2 ms
  2 / 4 heads in each SIMD group             5.9 / 11.9 ms    they share the reads of the keys, but need too many registers

A group is one SIMD group, but its barriers have to be threadgroup_barrier. With simdgroup_barrier an M2 with macOS 15.7 gave wrong and changing
results for rows 4 to 7 (error 0.25 to 0.35 instead of 4e-4), while an M4 Max with macOS 26.5 was right. Both take the same time.
"""
from metalport.gguf.build_moe import replace_once
from .build_prefill import HOST
from .build_prefill_v2 import MATMUL

KERNEL = r"""
struct mp_attn_few_args { int rows, heads, cells, shared, q_row, q_head, k_row, k_head, v_row, v_head, m_row; float scale; };
kernel void kernel_mp_attn_part(
        constant mp_attn_few_args & a [[buffer(0)]], device const char * q [[buffer(1)]], device const half * k [[buffer(2)]], device const half * v [[buffer(3)]],
        device const half * mask [[buffer(4)]], device float * tmp [[buffer(6)]], constant int & groups [[buffer(7)]], threadgroup float * scores [[threadgroup(0)]],
        uint3 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const int first = at.x*8, head = at.y, rows = min(a.rows - first, 8);
    k += head/a.shared*a.k_head; v += head/a.shared*a.v_head; mask += first*a.m_row;
    simdgroup_half8x8 in[16];
    simdgroup_float8x8 out[16];
    FOR_UNROLL (short i = 0; i < 16; ++i) {
        device const char * from = q + head*(long) a.q_head + first*(long) a.q_row;
        FOR_UNROLL (short e = 0; e < 2; ++e) { const short x = lane + 32*e; scores[x] = x/8 < rows ? ((device const float *) (from + x/8*(long) a.q_row))[8*i + x%8] : 0; }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_float8x8 x;
        simdgroup_load(x, scores, 8);
        FOR_UNROLL (short e = 0; e < 2; ++e) in[i].thread_elements()[e] = half(x.thread_elements()[e]);
        out[i] = make_filled_simdgroup_matrix<float, 8>(0.0f);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    scores[lane] = lane/8; scores[lane + 32] = lane/8 + 4;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 where;
    simdgroup_load(where, scores, 8);
    const short row[2] = {short(where.thread_elements()[0]), short(where.thread_elements()[1])};
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float most[8], sum[8];
    FOR_UNROLL (short r = 0; r < 8; ++r) { most[r] = -FLT_MAX/2; sum[r] = 0; }
    for (int c = at.z*32; c < a.cells; c += groups*32) {
        half seen[8];
        bool any = false;
        FOR_UNROLL (short r = 0; r < 8; ++r) { seen[r] = r < rows ? mask[r*a.m_row + c + lane] : -MAXHALF; any = any || seen[r] > -MAXHALF; }
        if (!simd_any(any)) continue;
        FOR_UNROLL (short b = 0; b < 4; ++b) {
            simdgroup_float8x8 s = make_filled_simdgroup_matrix<float, 8>(0.0f);
            FOR_UNROLL (short i = 0; i < 16; ++i) {
                simdgroup_half8x8 key;
                simdgroup_load(key, k + (c + 8*b)*(long) a.k_row + 8*i, a.k_row, 0, true);
                simdgroup_multiply_accumulate(s, in[i], key, s);
            }
            simdgroup_store(s, scores + 8*b, 32);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            float keep[8];
            bool less = false;
            FOR_UNROLL (short r = 0; r < 8; ++r) {
                threadgroup float & score = scores[r*32 + lane];
                const float s = score*a.scale + float(seen[r]);
                const float top = max(most[r], simd_max(s)), p = exp(s - top);
                keep[r] = exp(most[r] - top);
                less = less || keep[r] != 1;
                sum[r] = sum[r]*keep[r] + simd_sum(p);
                most[r] = top;
                score = p;
            }
            if (less) FOR_UNROLL (short e = 0; e < 2; ++e) { const float f = keep[row[e]]; FOR_UNROLL (short i = 0; i < 16; ++i) out[i].thread_elements()[e] *= f; }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        FOR_UNROLL (short b = 0; b < 4; ++b) {
            simdgroup_float8x8 x;
            simdgroup_load(x, scores + 8*b, 32);
            FOR_UNROLL (short i = 0; i < 16; ++i) {
                simdgroup_half8x8 value;
                simdgroup_load(value, v + (c + 8*b)*(long) a.v_row + 8*i, a.v_row);
                simdgroup_multiply_accumulate(out[i], x, value, out[i]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);     // the next block writes over these scores
    }
    device float * to = tmp + ((first/8*a.heads + head)*groups + at.z)*1040;
    FOR_UNROLL (short i = 0; i < 16; ++i) simdgroup_store(out[i], to + 8*i, 128);
    if (lane < 8) ((device float2 *) (to + 1024))[lane] = float2(most[lane], sum[lane]);
}
kernel void kernel_mp_attn_join(constant mp_attn_few_args & a [[buffer(0)]], device float * dst [[buffer(5)]], device const float * tmp [[buffer(6)]], constant int & groups [[buffer(7)]],
        uint2 at [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const int r = at.x%8; tmp += (at.x/8*a.heads + at.y)*groups*1040;
    float top = -FLT_MAX/2, total = 0; float4 res = 0;
    for (int p = 0; p < groups; ++p) top = max(top, ((device const float2 *) (tmp + p*1040 + 1024))[r].x);
    for (int p = 0; p < groups; ++p) {
        const float2 end = ((device const float2 *) (tmp + p*1040 + 1024))[r]; const float w = exp(end.x - top);
        total += w*end.y; res += w*((device const float4 *) (tmp + p*1040))[r*32 + lane];
    }
    ((device float4 *) dst)[(at.x*a.heads + at.y)*32 + lane] = total > 0 ? res/total : float4(0);
}
"""
CODE = r"""
struct mp_attn_few_args { int rows, heads, cells, shared, q_row, q_head, k_row, k_head, v_row, v_head, m_row; float scale; };
static bool mp_attn_few(ggml_metal_op_t ctx, int idx) {
    const ggml_tensor * op = ctx->node(idx), * q = op->src[0], * k = op->src[1], * v = op->src[2], * mask = op->src[3];
    float more[3];
    memcpy(more, op->op_params, sizeof(more));
    const char * unit = std::getenv("MP_M2_UNIT");
    if (!unit || std::strcmp(unit, "1") || ggml_metal_device_get_props(ctx->dev)->has_tensor || !mp_m2_part(ctx->dev, "ATTN")) return false;
    // Compiled with the first attention of any size, not in the middle of a long answer.
    auto part = mp_late_pipeline(ctx, "kernel_mp_attn_part"), join = mp_late_pipeline(ctx, "kernel_mp_attn_join");
    if (!mask || op->src[4] || op->src[5] || more[1] != 0 || more[2] != 0 || mask->type != GGML_TYPE_F16 || k->type != GGML_TYPE_F16 || v->type != GGML_TYPE_F16 || q->type != GGML_TYPE_F32) return false;
    if (q->ne[0] != 128 || k->ne[0] != 128 || v->ne[0] != 128 || q->ne[1] < 4 || q->ne[1] >= 20 || q->ne[3] != 1 || k->ne[3] != 1 || k->ne[1] % 32 || k->ne[1] < 512 || mask->ne[2] != 1 || mask->ne[3] != 1 || q->ne[2] % k->ne[2]) return false;
    const mp_attn_few_args args = {int(q->ne[1]), int(q->ne[2]), int(k->ne[1]), int(q->ne[2]/k->ne[2]), int(q->nb[1]), int(q->nb[2]), int(k->nb[1]/2), int(k->nb[2]/2), int(v->nb[1]/2), int(v->nb[2]/2), int(mask->nb[1]/2), more[0]};
    ggml_metal_encoder_t enc = ctx->enc;
    const int groups = 16;      // 8 rows of one group take 1,040 values, stock keeps 130*32 values free for every row
    ggml_metal_buffer_id to = ggml_metal_get_buffer_id(op), tmp = to;
    tmp.offs += ggml_nbytes(op) + ggml_metal_op_flash_attn_ext_extra_pad(op) + ggml_metal_op_flash_attn_ext_extra_blk(op);
    ggml_metal_encoder_set_pipeline(enc, part);
    ggml_metal_encoder_set_bytes(enc, (void *) &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(q), 1);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(k), 2);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(v), 3);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(mask), 4);
    ggml_metal_encoder_set_buffer(enc, to, 5);
    ggml_metal_encoder_set_buffer(enc, tmp, 6);
    ggml_metal_encoder_set_bytes(enc, (void *) &groups, sizeof(groups), 7);
    ggml_metal_encoder_set_threadgroup_memory_size(enc, 8*32*4, 0);
    ggml_metal_encoder_dispatch_threadgroups(enc, (args.rows + 7)/8, args.heads, groups, 32, 1, 1);
    ggml_metal_op_concurrency_reset(ctx);
    ggml_metal_encoder_set_pipeline(enc, join);
    ggml_metal_encoder_dispatch_threadgroups(enc, args.rows, args.heads, 1, 32, 1, 1);
    return true;
}
"""
START = "int ggml_metal_op_flash_attn_ext(ggml_metal_op_t ctx, int idx) {\n"


def apply(src):
    src = dict(src)
    src[HOST] = replace_once(src[HOST], START, CODE + START + "    if (mp_attn_few(ctx, idx)) return 1;\n")
    src[MATMUL] += KERNEL
    return src
