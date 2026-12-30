"""One feed-forward layer of Muse on a Mac without a matrix unit (M4), split between the GPU and the Neural Engine. Fast mode only.

usage: python -m validation.gguf.t_muse_layer_m4 METAL_SRC MUSE_Q4_K.gguf INPUTS.bin FOLDER compile|run [LAYER] [ROWS:ROWS,...]
compile starts no GPU work. ROWS:ROWS are the rows of gate and of up, and those of down, that the Neural Engine takes.

As t_muse_layer, but INT8 brings such a GPU nothing. So it calculates its own rows with the half products of build_t_m2_prompt,
which exact mode uses, and only the rows of the Neural Engine are rounded:
  GPU     all products on the GPU, in half
  split   the first rows of each product on the Neural Engine in INT8 with the large columns apart, the rest on the GPU at the same time
Limits, set before the first run on 30 December 2026: the error of the layer is no larger than that of museApart on the M5, which passed
the quality tests (2.22e-2 in layer 5, 4.53e-2 in layer 50), and the layer is at least 1.35 times as fast.
"""
from pathlib import Path
import subprocess
import sys

from . import build_t_m2_prompt as m2
from . import build_t_muse_apart as apart
from . import build_t_muse_flat as flat
from . import t_muse_layer as m5
from .build_prefill_v2 import MATMUL
from .t_muse_kernel import join

SPLITS = "11520:3840,12544:4160,13568:4480"
ADD = r"""
// The columns taken out for the rows of the Neural Engine, and its results, which are sums times 2^-15. One SIMD group for 64 tokens x 32 rows.
// more: values from one token to the next in dst, 1 if each tile of 128 tokens has columns of its own
kernel void kernel_mp_split_add(constant mp_int8_args & a [[buffer(0)]], device const block_q4_K * w [[buffer(1)]],
        device const half * large [[buffer(2)]], device const float2 * steps [[buffer(3)]], device const uint * list [[buffer(4)]],
        device const float * scales [[buffer(5)]], device const half * sums [[buffer(6)]], device float * dst [[buffer(7)]],
        constant int2 & more [[buffer(8)]], threadgroup half * apart [[threadgroup(0)]], threadgroup float * few [[threadgroup(1)]],
        uint2 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const int ra = tg.y*32, rb = tg.x*64, most = a.unused;
    w += ulong(ra + lane)*(a.K/256);
    large += ulong(rb)*most;
    if (more.y) list += ulong(rb/128)*most;
    const float to_codes = 256/scales[ra + lane];
    for (int i = 0; i < most; ++i) {
        const uint p = list[i];
        half v = 0;
        if (p != MP_APART_NONE) {
            device const block_q4_K & from = w[p/256];
            const ushort step = ushort(rint(float(from.d)*(from.scales[0] & 63)*to_codes));
            const ushort zero = ushort(rint(128*256 + 128 - float(from.dmin)*(from.scales[4] & 63)*to_codes));
            v = half(int(((from.qs[p%256/2] >> (p%2*4) & 15)*step + zero) >> 8 & 255) - 128);
        }
        apart[lane*most + i] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 sum[32];
    FOR_UNROLL (short i = 0; i < 32; ++i) sum[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    for (int k = 0; k < most; k += 8) {
        simdgroup_half8x8 ws[4], xs[8];
        FOR_UNROLL (short i = 0; i < 4; ++i) simdgroup_load(ws[i], apart + i*8*most + k, most, 0, true);
        FOR_UNROLL (short i = 0; i < 8; ++i) simdgroup_load(xs[i], large + i*8*most + k, most, 0, false);
        FOR_UNROLL (short i = 0; i < 32; ++i) simdgroup_multiply_accumulate(sum[i], xs[i/4], ws[i%4], sum[i]);
    }
    FOR_UNROLL (short i = 0; i < 32; ++i) simdgroup_store(sum[i], few + 8*(i%4) + 256*(i/4), 32, 0, false);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short t = lane; t < 64; t += 32) {
        const float2 step = steps[rb + t];
        device const half * from = sums + ulong(rb + t)*a.M + ra;
        device float * to = dst + ulong(rb + t)*more.x + ra;
        for (short j = 0; j < 32; ++j) to[j] = (float(from[j])*32768*step.x + few[32*t + j]*step.y)*scales[ra + j];
    }
}
"""


def kernel(text, name):
    first = text.index(f"kernel void {name}(")
    return text[first:text.index("\n}\n", first) + 3]


def kernels():
    """The kernels that need no matrix unit, without the guard that keeps them from being compiled on such a chip."""
    marks = apart.KERNELS[apart.KERNELS.index("#define MP_APART_NONE"):apart.KERNELS.index("\n// One threadgroup of 32 for each token.\n")]
    parts = [marks, "template<int PARTS>\n" + kernel(flat.KERNELS, "kernel_mp_flat_rows"),
             'template [[host_name("kernel_mp_flat_rows_1")]] kernel decltype(kernel_mp_flat_rows<1>) kernel_mp_flat_rows<1>;\n']
    parts += [kernel(apart.KERNELS, "kernel_mp_apart_" + n) for n in ("sizes", "peaks", "pick", "join", "inputs", "inputs_all")]
    parts += [kernel(m5.KERNELS, "kernel_mp_share_" + n) for n in ("unpack", "middle")]
    weights = m2.WEIGHT.replace("@T@", "q4_K").replace("@NL@", "QK_NL")
    return "\nstruct mp_int8_args { int K, M, N, unused; };\n" + "\n".join(parts) + ADD + m2.SHADER.replace("@WEIGHTS@", weights).replace("@SLICES@", "")


def tool(src, out):
    src, out = Path(src), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "layer_m4.metal").write_text(join(MATMUL, {MATMUL: (src / MATMUL).read_text() + kernels()}, src, {MATMUL}))
    from .t_muse_ane import FRAMEWORKS
    subprocess.run(["clang++", "-std=c++17", "-O2", "-fobjc-arc", Path(__file__).with_suffix(".mm"),
                    *(part for name in FRAMEWORKS for part in ("-framework", name)), "-o", out / "t_muse_layer_m4"], check=True)
    return out / "t_muse_layer_m4"


def main(src, model, inputs, out, what, layer=5, splits=SPLITS):
    out = Path(out).resolve()
    program = tool(src, out)
    if what != "compile":
        m5.data(model, inputs, out, int(layer))
    return subprocess.run([program, out, what, splits], text=True, capture_output=True)


if __name__ == "__main__":
    if not 6 <= len(sys.argv) <= 8 or sys.argv[5] not in ("compile", "run"):
        raise SystemExit(__doc__)
    done = main(*sys.argv[1:])
    print(done.stdout + done.stderr, end="")
    raise SystemExit(done.returncode)
