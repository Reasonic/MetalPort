"""How to feed the matrix unit without unpacking Q4_K weights again for every 128 tokens. Kernels only, no model.

usage: python -m validation.gguf.t_muse_feed METAL_SRC FOLDER compile|rate
METAL_SRC is ggml/src/ggml-metal of the pinned source. compile starts no GPU work. rate uses the GPU for about 10 s and 0.5 GB.

A tile of 256 tokens was 2 to 3 times slower than one of 128 (t_muse_probe tiles). These lines tell why:
  one tile of 256      one multiply for 256 tokens, 4 SIMD groups. "8 groups" has the usual number of results per thread
  two tiles of 128     two multiplies for each unpacked piece of the weights, so as many results per thread as 256 tokens
  unit                 without reading and unpacking for every step. Slow here means the multiply itself is slow
And these are the way around larger tiles:
  scratch R            unpack R weight rows into a buffer, multiply all 2,048 tokens with it, go on with the next R rows
int8 has INT8 inputs, float has FP32 inputs and FP16 weights like stock. All use made-up weights, only the time counts.
"""
import subprocess
import sys
from pathlib import Path

from . import build_t_muse as muse
from .build_prefill_v2 import MATMUL
from .t_muse_kernel import join

SHADER = r"""
#ifdef GGML_METAL_HAS_TENSOR
struct mp_feed_args { int K, M, N, rows_first, base, rows; };
template<typename W> static inline void mp_feed_unpack(uint four, float d, float m, thread W * v) {
    const uchar4 lo = as_type<uchar4>(four & 0x0f0f0f0fu), hi = as_type<uchar4>((four >> 4) & 0x0f0f0f0fu);
    FOR_UNROLL (short j = 0; j < 4; ++j) {
        v[2*j]     = is_same<W, half>::value ? W(d*float(lo[j]) - m) : W(int(lo[j]) - 8);
        v[2*j + 1] = is_same<W, half>::value ? W(d*float(hi[j]) - m) : W(int(hi[j]) - 8);
    }
}
static inline int2 mp_feed_place(constant mp_feed_args & a, uint2 tg, int tokens) {
    const uint across = (uint(a.N) + tokens - 1)/tokens, down = uint(a.rows)/64, slot = tg.y*across + tg.x;
    return int2((a.rows_first ? slot%down : tg.y)*64, (a.rows_first ? slot/down : tg.x)*tokens);
}

template<typename X, typename W, typename C, int COLS, int TOKENS, int PARTS, int GROUPS, bool WORK>
kernel void kernel_mp_feed(constant mp_feed_args & a [[buffer(0)]], device const uchar * w [[buffer(1)]], device X * x [[buffer(2)]],
        device float * dst [[buffer(3)]], threadgroup W * codes [[threadgroup(0)]],
        uint2 tg [[threadgroup_position_in_grid]], ushort t [[thread_index_in_threadgroup]]) {
    using mpp::tensor_ops::matmul2d;
    using mpp::tensor_ops::matmul2d_descriptor;
    constexpr short TEAM = GROUPS/2;        // threads for each weight row
    const int2 at = mp_feed_place(a, tg, TOKENS*PARTS);
    const int ra = at.x, rb = at.y, blocks = a.K/256;
    matmul2d<matmul2d_descriptor(TOKENS, 64, COLS, false, true, true, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<GROUPS>> mm;
    device const block_q4_K * mine = (device const block_q4_K *) w + ulong(ra + t/TEAM)*blocks;
    auto weights = tensor(codes, dextents<int, 2>(COLS, 64));
    auto shape = tensor(x, dextents<int, 2>(COLS, a.N), array<int, 2>({1, a.K}));
    auto c = mm.template get_destination_cooperative_tensor<decltype(shape), decltype(weights), C>();
    auto e = mm.template get_destination_cooperative_tensor<decltype(shape), decltype(weights), C>();
    for (ushort i = 0; i < c.get_capacity(); ++i) if (c.is_valid_element(i)) { c[i] = 0; if (PARTS == 2) e[i] = 0; }
    for (int k = 0; k < a.K; k += COLS) {
        if (WORK || k == 0) {
            device const block_q4_K & p = mine[k/256];
            const float d = float(p.d)*(p.scales[0] & 63), m = float(p.dmin)*(p.scales[4] & 63);
            device const uint * packed = (device const uint *)(p.qs + k%256/2) + t%TEAM*(COLS/8/TEAM);
            threadgroup W * out = codes + t/TEAM*COLS + t%TEAM*(COLS/TEAM);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            FOR_UNROLL (int v = 0; v < COLS/8/TEAM; ++v) {
                W eight[8];
                mp_feed_unpack(packed[v], d, m, eight);
                FOR_UNROLL (short j = 0; j < 8; ++j) out[8*v + j] = eight[j];
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        device X * from = x + (WORK ? k + ulong(rb)*a.K : 0);
        auto one = tensor(from, dextents<int, 2>(COLS, TOKENS), array<int, 2>({1, a.K}));
        mm.run(one, weights, c);
        if (PARTS == 2) {
            auto two = tensor(from + ulong(TOKENS)*a.K, dextents<int, 2>(COLS, TOKENS), array<int, 2>({1, a.K}));
            mm.run(two, weights, e);
        }
    }
    for (ushort i = 0; i < c.get_capacity(); ++i) if (c.is_valid_element(i)) {
        auto o = c.get_multidimensional_index(i);
        dst[ulong(rb + o[1])*a.M + ra + o[0]] = float(c[i]);
        if (PARTS == 2) dst[ulong(rb + TOKENS + o[1])*a.M + ra + o[0]] = float(e[i]);
    }
}

// One block of 256 weights for each threadgroup of 32 threads.
template<typename W>
kernel void kernel_mp_feed_fill(constant mp_feed_args & a [[buffer(0)]], device const uchar * w [[buffer(1)]], device W * scratch [[buffer(2)]],
        uint2 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_threadgroup]]) {
    device const block_q4_K & p = ((device const block_q4_K *) w)[ulong(a.base + tg.y)*(a.K/256) + tg.x];
    W eight[8];
    mp_feed_unpack(((device const uint *) p.qs)[lane], float(p.d)*(p.scales[0] & 63), float(p.dmin)*(p.scales[4] & 63), eight);
    device W * out = scratch + ulong(tg.y)*a.K + tg.x*256 + lane*8;
    FOR_UNROLL (short j = 0; j < 8; ++j) out[j] = eight[j];
}
template<typename X, typename W, typename C>
kernel void kernel_mp_feed_scratch(constant mp_feed_args & a [[buffer(0)]], device W * scratch [[buffer(1)]], device X * x [[buffer(2)]],
        device float * dst [[buffer(3)]], uint2 tg [[threadgroup_position_in_grid]]) {
    using mpp::tensor_ops::matmul2d;
    using mpp::tensor_ops::matmul2d_descriptor;
    constexpr int COLS = 256;
    const int2 at = mp_feed_place(a, tg, 128);
    matmul2d<matmul2d_descriptor(128, 64, COLS, false, true, true, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<4>> mm;
    auto shape = tensor(x, dextents<int, 2>(COLS, a.N), array<int, 2>({1, a.K}));
    auto like = tensor(scratch, dextents<int, 2>(COLS, 64), array<int, 2>({1, a.K}));
    auto c = mm.template get_destination_cooperative_tensor<decltype(shape), decltype(like), C>();
    for (ushort i = 0; i < c.get_capacity(); ++i) if (c.is_valid_element(i)) c[i] = 0;
    for (int k = 0; k < a.K; k += COLS) {
        auto inputs = tensor(x + k + ulong(at.y)*a.K, dextents<int, 2>(COLS, 128), array<int, 2>({1, a.K}));
        auto weights = tensor(scratch + k + ulong(at.x)*a.K, dextents<int, 2>(COLS, 64), array<int, 2>({1, a.K}));
        mm.run(inputs, weights, c);
    }
    for (ushort i = 0; i < c.get_capacity(); ++i) if (c.is_valid_element(i)) {
        auto o = c.get_multidimensional_index(i);
        dst[ulong(at.y + o[1])*a.M + a.base + at.x + o[0]] = float(c[i]);
    }
}
@INSTANCES@
#endif
"""
TYPES = {"int8": ("int8_t", "int8_t", "int", 256), "float": ("float", "half", "float", 128)}
# name: tokens in one multiply, multiplies, SIMD groups
SHAPES = {"128": (128, 1, 4), "256": (256, 1, 4), "256wide": (256, 1, 8), "2x128": (128, 2, 4)}


def shader():
    lines = []
    def add(host, call):
        lines.append(f'template [[host_name("{host}")]] kernel decltype({call}) {call};')
    for name, (x, w, c, cols) in TYPES.items():
        for shape, (tokens, parts, groups) in SHAPES.items():
            for stage, work in (("unit", "false"), ("full", "true")):
                add(f"feed_{name}_{shape}_{stage}", f"kernel_mp_feed<{x}, {w}, {c}, {cols}, {tokens}, {parts}, {groups}, {work}>")
        add(f"feed_{name}_fill", f"kernel_mp_feed_fill<{w}>")
        add(f"feed_{name}_scratch", f"kernel_mp_feed_scratch<{x}, {w}, {c}>")
    return SHADER.replace("@INSTANCES@", "\n".join(lines))


def main(src, out, what):
    src, out = Path(src), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    raw = {name: (src / name).read_text() for name in muse.HASHES}
    raw[MATMUL] += shader()
    (out / "feed.metal").write_text(join(MATMUL, raw, src, {MATMUL}))
    subprocess.run(["clang++", "-std=c++17", "-O2", "-fobjc-arc", Path(__file__).with_name("t_muse_feed.mm"), "-framework", "Foundation",
                    "-framework", "Metal", "-o", out / "t_muse_feed"], check=True)
    return subprocess.run([out / "t_muse_feed", out / "feed.metal", what], text=True, capture_output=True)


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[3] not in ("compile", "rate"):
        raise SystemExit(__doc__)
    done = main(*sys.argv[1:])
    print(done.stdout + done.stderr, end="")
    raise SystemExit(done.returncode)
