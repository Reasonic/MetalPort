"""Window attention that loads keys and values straight into the matrix unit's registers.

Today eight SIMD groups work together on 32 cache rows: copy keys into threadgroup memory, wait, score, wait, copy
values, wait, blend, wait. Diagnosis (run 115129): about 60% of the time is neither products nor memory.
Here each SIMD group scores its own 32 rows, 256 rows per step in all. The weights go through one 16 KB table, then each
group blends all 256 rows for its own 32 of the 256 output dimensions. Two waits per 256 rows, keys and values are
never staged. Products stay in half precision with FP32 sums and the running maximum rule is the same.
Not bit-exact, like windowAttention itself. direct: on t_expert_any:expertAny. Left-over windows keep the old kernel.
"""
from . import build_t_expert_any as any_count
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_prefill_v2 import MATMUL

MODES = ("direct", "directAudit")
HASHES = any_count.HASHES
MEMORY = "size_t(8*32*32*2 + 8*32*4 + 8*4*32*2 + 3*32*4 + 16)"
KERNEL = r"""
#ifdef GGML_METAL_HAS_TENSOR
kernel void kernel_mp_window_direct(constant mp_window_args & a [[buffer(0)]], device const half * q [[buffer(1)]],
        device const half * k [[buffer(2)]], device const half * v [[buffer(3)]], device const half * mask [[buffer(4)]],
        device const int * list [[buffer(5)]], device float * dst [[buffer(6)]], threadgroup half * probs [[threadgroup(0)]],
        uint2 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr int W = 4, G = 8, C = 32, D = 256, R = 32, S = 8;
    // probs: [S blocks][R][C]
    threadgroup float * tops = (threadgroup float *)(probs + S*R*C);    // [S][R] largest score per block, at the end the sums
    threadgroup half * bias = (threadgroup half *)(tops + S*R);         // [S][W][C]
    threadgroup float * top = (threadgroup float *)(bias + S*W*C);      // [R] running maximum
    threadgroup float * gain = top + R;                                 // [R]
    threadgroup int * moved = (threadgroup int *)(gain + R);
    const int first = tg.x*W;
    q += ulong(tg.y*a.queries + first)*G*D;
    k += ulong(tg.y)*a.kvhead;
    v += ulong(tg.y)*a.kvhead;
    list += tg.x*a.stride;
    using namespace mpp::tensor_ops;
    matmul2d<matmul2d_descriptor(R, C, 32, false, true, true, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroup> score;
    matmul2d<matmul2d_descriptor(R, 32, C, false, false, true, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroup> blend;
    auto l = score.get_left_input_cooperative_tensor<half, half, float>();
    auto r = score.get_right_input_cooperative_tensor<half, half, float>();
    auto dots = score.get_destination_cooperative_tensor<decltype(l), decltype(r), float>();
    auto vl = blend.get_left_input_cooperative_tensor<half, half, float>();
    auto vr = blend.get_right_input_cooperative_tensor<half, half, float>();
    auto sum = blend.get_destination_cooperative_tensor<decltype(vl), decltype(vr), float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < sum.get_capacity(); ++i) sum[i] = 0;
    float total = 0;                    // of row `lane`, over this group's blocks
    if (sg == 0) top[lane] = -FLT_MAX/2;
    if (sg == 0 && lane == 0) moved[0] = -1;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const auto live = [](half b) { return (as_type<ushort>(b) & 0x7c00) != 0x7c00; };
    for (int base = 0; base < a.stride && list[base] >= 0; base += S*C) {
        // The list ends at a tile that starts with -1. Nothing behind it is written.
        int blocks = 1;
        while (blocks < S && base + blocks*C < a.stride && list[base + blocks*C] >= 0) ++blocks;
        const bool mine = sg < blocks;
        device const int * at = list + base + sg*C;
        threadgroup half * out = probs + sg*R*C;
        if (mine) {
            const int row = at[lane];
            FOR_UNROLL (int w = 0; w < W; ++w) bias[(sg*W + w)*C + lane] = row < 0 ? -HUGE_VALH : mask[ulong(first + w)*a.mask + row];
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < dots.get_capacity(); ++i) dots[i] = 0;
            FOR_UNROLL (int s = 0; s < D/32; ++s) {
                #pragma clang loop unroll(full)
                for (ushort i = 0; i < l.get_capacity(); i += 4) {
                    const auto p = l.get_multidimensional_index(i);
                    const half4 x = *(device const half4 *)(q + p[1]*D + s*32 + p[0]);
                    FOR_UNROLL (ushort n = 0; n < 4; ++n) l[i + n] = x[n];
                }
                #pragma clang loop unroll(full)
                for (ushort i = 0; i < r.get_capacity(); i += 4) {
                    const auto p = r.get_multidimensional_index(i);
                    const int from = at[p[1]];
                    const half4 x = from < 0 ? half4(0) : *(device const half4 *)(k + ulong(from)*a.row + s*32 + p[0]);
                    FOR_UNROLL (ushort n = 0; n < 4; ++n) r[i + n] = x[n];
                }
                score.run(l, r, dots);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
            bool over = false;
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < dots.get_capacity(); ++i) {
                const auto p = dots.get_multidimensional_index(i);
                const half b = bias[(sg*W + p[1]/G)*C + p[0]];
                const float x = dots[i] + float(b) - top[p[1]];
                over |= live(b) && x > 8;
                out[p[1]*C + p[0]] = live(b) ? half(exp(min(x, 8.f))) : 0.h;
            }
            if (over) moved[0] = base;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (moved[0] == base) {
            // Rare: some maximum grew by more than 8. Move it, redo these weights and rescale the sums.
            float4 best[R/4];
            FOR_UNROLL (int j = 0; j < R/4; ++j) best[j] = -FLT_MAX;
            if (mine) {
                #pragma clang loop unroll(full)
                for (ushort i = 0; i < dots.get_capacity(); ++i) {
                    const auto p = dots.get_multidimensional_index(i);
                    const half b = bias[(sg*W + p[1]/G)*C + p[0]];
                    if (live(b)) best[p[1]/4][p[1]%4] = max(best[p[1]/4][p[1]%4], dots[i] + float(b));
                }
            }
            FOR_UNROLL (int j = 0; j < R/4; ++j) {
                best[j] = simd_max(best[j]);
                if (lane/4 == j) tops[sg*R + lane] = best[j][lane%4];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            const float old = top[lane];
            float m = -FLT_MAX;
            FOR_UNROLL (int j = 0; j < S; ++j) m = max(m, tops[j*R + lane]);
            const float next = m > old + 8 ? m : old, g = next == old ? 1.f : exp(old - next);
            total *= g;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0) { top[lane] = next; gain[lane] = g; }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (mine) {
                #pragma clang loop unroll(full)
                for (ushort i = 0; i < dots.get_capacity(); ++i) {
                    const auto p = dots.get_multidimensional_index(i);
                    const half b = bias[(sg*W + p[1]/G)*C + p[0]];
                    out[p[1]*C + p[0]] = live(b) ? half(exp(dots[i] + float(b) - top[p[1]])) : 0.h;
                }
            }
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < sum.get_capacity(); ++i) sum[i] *= gain[sum.get_multidimensional_index(i)[1]];
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (mine) {
            float4 part = 0;
            FOR_UNROLL (int j = 0; j < C/4; ++j) part += float4(((threadgroup const half4 *)(out + lane*C))[j]);
            total += part.x + part.y + part.z + part.w;
        }
        for (int b = 0; b < blocks; ++b) {
            threadgroup const half * from = probs + b*R*C;
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < vl.get_capacity(); i += 4) {
                const auto p = vl.get_multidimensional_index(i);
                const half4 x = *(threadgroup const half4 *)(from + p[1]*C + p[0]);
                FOR_UNROLL (ushort n = 0; n < 4; ++n) vl[i + n] = x[n];
            }
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < vr.get_capacity(); i += 4) {
                const auto p = vr.get_multidimensional_index(i);
                const int row = list[base + b*C + p[1]];
                const half4 x = row < 0 ? half4(0) : *(device const half4 *)(v + ulong(row)*a.row + sg*32 + p[0]);
                FOR_UNROLL (ushort n = 0; n < 4; ++n) vr[i + n] = x[n];
            }
            blend.run(vl, vr, sum);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (blocks < S) break;   // the end mark lies inside this step, not at the next one
    }
    tops[sg*R + lane] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        float all = 0;
        FOR_UNROLL (int j = 0; j < S; ++j) all += tops[j*R + lane];
        gain[lane] = all == 0 ? 0 : 1/all;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < sum.get_capacity(); ++i) {
        const auto p = sum.get_multidimensional_index(i);
        dst[(ulong(first + p[1]/G)*a.heads + tg.y*G + p[1]%G)*D + sg*32 + p[0]] = sum[i]*gain[p[1]];
    }
}
#endif
"""


def apply(src, audit=False):
    h = src[HOST]
    h = replace_once(h, 'auto main = get("kernel_mp_window_attention_" + std::to_string(window));',
                     'auto main = get("kernel_mp_window_direct"), old = get("kernel_mp_window_attention_4");')
    h = replace_once(h, "    const size_t memory = GGML_PAD(size_t(rows)*32*6 + rows*8 + 16 + window*32*2 + 32*256*2, 16);",
                     f"    const size_t memory = GGML_PAD(std::max({MEMORY}, size_t(rows)*32*6 + rows*8 + 16 + window*32*2 + 32*256*2), 16);\n"
                     "    if (!main.pipeline || ggml_metal_pipeline_max_theads_per_threadgroup(main) < 256) main = old;"
                     + (r' std::fprintf(stderr, "MPTRACE DIRECT %d %d\n", int(k->ne[1]), int(q->ne[1]));' if audit else ""))
    return {**src, HOST: h, MATMUL: src[MATMUL] + KERNEL}


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    audit = mode.endswith("Audit")
    return apply(any_count.patch_sources(raw, "expertAny" + ("Audit" if audit else "")), audit)


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
