"""Follow-up to build_t_exact_prompt (freeze B), not part of the freeze: sums are folded by halving from the first level on.

simd_sum adds neighbours first. Instead of a quad_sum per value, a lane keeps one of two values and hands the other to its
neighbour, so both sums finish in one exchange. Each level halves the number of values, with the same two operands per addition.
nextAttention: 4 keys x 8 heads at once (probe 154352: 15.85 -> 14.9 ms per layer at 16K keys). nextDelta: eight rows at once.
nextAll: both. The index kernel is unchanged.
"""
from . import build_t_decode_release as release
from . import build_t_exact_prompt as exact
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_prefill_v2 import MATMUL

PARTS = {"nextAttention": ("attention",), "nextDelta": ("delta",), "nextAll": ("attention", "delta")}
MODES = tuple(m + a for m in PARTS for a in ("", "Audit"))
HASHES = exact.HASHES

FOLD = r"""
// The lane keeps a or b by bit B of its number and adds the same value of the lane across that bit.
template<ushort B, typename V> inline V mp_exact_fold(V a, V b, ushort lane) {
#pragma METAL fp math_mode(safe)
    const V kept = lane & B ? b : a, given = lane & B ? a : b;
    return kept + simd_shuffle_xor(given, B);
}
// The same inside a quad: bits 1 and 2.
template<ushort B, typename V> inline V mp_exact_near(V a, V b, ushort lane) {
#pragma METAL fp math_mode(safe)
    const V kept = lane & B ? b : a, given = lane & B ? a : b;
    return kept + quad_shuffle_xor(given, B);
}
"""


def between(text, first, last, new):
    """Replace from `first` up to `last`, both unique after the start of the kernel."""
    a = text.index(first)
    b = text.index(last, a)
    return text[:a] + new + text[b:]


def attention(text):
    at = text.index("kernel void kernel_mp_exact_attention(")
    return text[:at] + between(text[at:], "            float4 part[Q];\n", "        simdgroup_barrier(mem_flags::mem_threadgroup);\n        float prob[Q];", """\
            float4 part[4][2];   // [key][heads 0 to 3, 4 to 7]
            FOR_UNROLL (short c = 0; c < 4; ++c) {
                const short col = batch + c;
                device const half4 * src = (device const half4 *)(k + simd_shuffle(kpos, ushort(col < count ? col : 0))) + lane;
                const float4 a = float4(src[0]), b = float4(src[32]);
                FOR_UNROLL (short h = 0; h < Q; ++h) part[c][h/4][h%4] = dot(a, float4(query[h][0])) + dot(b, float4(query[h][1]));
            }
            float4 half0[2];
            FOR_UNROLL (short g = 0; g < 2; ++g)
                half0[g] = mp_exact_near<2>(mp_exact_near<1>(part[0][g], part[1][g], lane), mp_exact_near<1>(part[2][g], part[3][g], lane), lane);
            const float4 four = mp_exact_fold<4>(half0[0], half0[1], lane);
            const float s0 = mp_exact_fold<8>(four.x, four.z, lane), s1 = mp_exact_fold<8>(four.y, four.w, lane);
            const short head = (lane >> 2 & 1)*4 + (lane >> 3 & 1)*2 + (lane >> 4);
            // Rows past `count` are written but never read.
            ((threadgroup float *)table)[(batch + (lane & 3))*8 + head] = mp_exact_fold<16>(s0, s1, lane);
        }
""")


def delta(text):
    at = text.index("kernel void kernel_mp_exact_delta(")
    text = text[:at] + r"""// Lane j of every eight takes sum j.
inline float mp_exact_eight(thread const float * p, ushort lane) {
#pragma METAL fp math_mode(safe)
    const float2 a = mp_exact_near<2>(mp_exact_near<1>(float2(p[0], p[4]), float2(p[1], p[5]), lane), mp_exact_near<1>(float2(p[2], p[6]), float2(p[3], p[7]), lane), lane);
    float x = mp_exact_fold<4>(a.x, a.y, lane);
    x = x + simd_shuffle_xor(x, ushort(8));
    return x + simd_shuffle_xor(x, ushort(16));
}
""" + text[at:]
    at = text.index("kernel void kernel_mp_exact_delta(")
    return text[:at] + between(text[at:], "        FOR_UNROLL (short f = 0; f < R; f += 4) {\n", "    }\n    if (args.n_pend > 0 && args.keep) return;", """\
        float part[R];
        FOR_UNROLL (short r = 0; r < R; ++r) {
            acc[r] *= decay;
            float sum = 0;
            FOR_UNROLL (short j = 0; j < 4; ++j) sum += acc[r][j]*kt[j];
            part[r] = sum;
        }
        const float seen = mp_exact_eight(part, lane), far = simd_shuffle_xor(seen, ushort(4));
        const float low = lane & 4 ? far : seen, high = lane & 4 ? seen : far;
        FOR_UNROLL (short r = 0; r < R; ++r) {
            const float residual = (value[r] - quad_broadcast(r < 4 ? low : high, ushort(r & 3)))*beta;
            acc[r] += kt*residual;
            float sum = 0;
            FOR_UNROLL (short j = 0; j < 4; ++j) sum += acc[r][j]*qt[j];
            part[r] = sum;
        }
        const float score = mp_exact_eight(part, lane);
        if (lane < 8) y[t*args.ne21*D + lane] = score*scale;
""")


def apply(src, parts):
    """On sources that already hold build_t_exact_prompt's kernels."""
    text = replace_once(src[MATMUL], exact.FINISH, exact.FINISH + FOLD)
    for part in parts:
        text = {"attention": attention, "delta": delta}[part](text)
    return {**src, MATMUL: text}


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    base = release.patch_sources(raw, "finalExactChain")
    return apply(exact.apply(base, ("attention", "delta", "index"), mode.endswith("Audit")), PARTS[mode.removesuffix("Audit")])


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
