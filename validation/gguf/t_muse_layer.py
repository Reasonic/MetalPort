"""One feed-forward layer of Muse, split between the GPU and the Neural Engine. Real weights and inputs, 2,048 tokens. Fast mode only.

usage: python -m validation.gguf.t_muse_layer METAL_SRC MUSE_Q4_K.gguf INPUTS.bin FOLDER compile|run [LAYER] [ROWS:ROWS,...]
compile starts no GPU work. ROWS:ROWS are the rows of gate and of up, and those of down, that the Neural Engine takes.

Both ways calculate down(SiLU(gate(x)) * up(x)) as museApart does (see t_muse_share for the plan):
  GPU     all products on the GPU, inputs prepared once for gate and up, as in museApartOnce
  split   the first rows of each product on the Neural Engine, the rest on the GPU at the same time
Printed are the time of the layer from the first command buffer to the last result, the time of the Neural Engine, and the error
against the exact layer in FP64 for the 128 tokens that INPUTS.bin holds. They are repeated to fill 2,048 tokens.
"""
from pathlib import Path
import subprocess
import sys

import numpy as np

from . import build_t_muse_apart as builds
from .build_moe import replace_once
from .build_prefill_v2 import MATMUL
from .t_muse_flat import Weights, records
from .t_muse_kernel import join

TOKENS, SPLITS = 2048, "8960:2688,9984:3072,8192:2688"
KERNELS = r"""
#ifdef GGML_METAL_HAS_TENSOR
// One threadgroup of 32 for each row: all weights as the INT8 values of the product, in the order of the packed codes.
kernel void kernel_mp_share_unpack(constant mp_int8_args & a [[buffer(0)]], device const block_q4_K * w [[buffer(1)]],
        device const float * scales [[buffer(2)]], device char4 * out [[buffer(3)]],
        uint m [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const int blocks = a.K/256;
    w += ulong(m)*blocks;
    out += ulong(m)*(a.K/4);
    const float to_codes = 256/scales[m];
    for (int b = 0; b < blocks; ++b) {
        device const block_q4_K & from = w[b];
        const ushort step = ushort(rint(float(from.d)*(from.scales[0] & 63)*to_codes));
        const ushort zero = ushort(rint(128*256 + 128 - float(from.dmin)*(from.scales[4] & 63)*to_codes));
        const uint four = ((device const uint *) from.qs)[lane];
        const ushort4 lo = (ushort4(as_type<uchar4>(four & 0x0f0f0f0fu))*step + zero) >> 8;
        const ushort4 hi = (ushort4(as_type<uchar4>((four >> 4) & 0x0f0f0f0fu))*step + zero) >> 8;
        out[64*b + 2*lane]     = as_type<char4>(uchar4(lo.x, hi.x, lo.y, hi.y) ^ uchar4(128));
        out[64*b + 2*lane + 1] = as_type<char4>(uchar4(lo.z, hi.z, lo.w, hi.w) ^ uchar4(128));
    }
}

// The columns taken out for the rows of the Neural Engine, and its results: sums times 2^-15.
// more: values from one token to the next in dst, 1 if each tile of 128 tokens has columns of its own
kernel void kernel_mp_share_add(constant mp_int8_args & a [[buffer(0)]], device const block_q4_K * w [[buffer(1)]],
        device half * large [[buffer(2)]], device const float2 * steps [[buffer(3)]], device const uint * list [[buffer(4)]],
        device const float * scales [[buffer(5)]], device const half * sums [[buffer(6)]], device float * dst [[buffer(7)]],
        constant int2 & more [[buffer(8)]], threadgroup char * apart [[threadgroup(0)]],
        uint2 tg [[threadgroup_position_in_grid]], ushort t [[thread_index_in_threadgroup]]) {
    using mpp::tensor_ops::matmul2d;
    using mpp::tensor_ops::matmul2d_descriptor;
    constexpr int ROWS = 64, TOKENS = 128;
    const int ra = tg.y*ROWS, rb = tg.x*TOKENS;
    const ushort row = t/2;
    w += ulong(ra + row)*(a.K/256);
    large += ulong(rb)*a.unused;
    if (more.y) list += ulong(tg.x)*a.unused;
    steps += rb;
    scales += ra;
    sums += ulong(rb)*a.M + ra;
    dst += ulong(rb)*more.x + ra;
    const float to_codes = 256/scales[row];
    for (int i = t%2; i < a.unused; i += 2) {
        const uint p = list[i];
        char v = 0;
        if (p != MP_APART_NONE) {
            device const block_q4_K & from = w[p/256];
            const ushort step = ushort(rint(float(from.d)*(from.scales[0] & 63)*to_codes));
            const ushort zero = ushort(rint(128*256 + 128 - float(from.dmin)*(from.scales[4] & 63)*to_codes));
            v = char(int(((from.qs[p%256/2] >> (p%2*4) & 15)*step + zero) >> 8 & 255) - 128);
        }
        apart[row*a.unused + i] = v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    matmul2d<matmul2d_descriptor(TOKENS, ROWS, 64, false, true, true, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<4>> few;
    auto part = tensor((threadgroup int8_t *) apart, dextents<int, 2>(64, ROWS), array<int, 2>({1, a.unused}));
    auto some = tensor(large, dextents<int, 2>(64, a.N - rb), array<int, 2>({1, a.unused}));
    auto s = few.template get_destination_cooperative_tensor<decltype(some), decltype(part), float>();
    for (ushort i = 0; i < s.get_capacity(); ++i) if (s.is_valid_element(i)) s[i] = 0;
    for (int k = 0; k < a.unused; k += 64) {
        auto inputs = tensor(large + k, dextents<int, 2>(64, a.N - rb), array<int, 2>({1, a.unused}));
        auto columns = tensor((threadgroup int8_t *) apart + k, dextents<int, 2>(64, ROWS), array<int, 2>({1, a.unused}));
        few.run(inputs, columns, s);
    }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < s.get_capacity(); ++i) {
        if (i >= 128 || !s.is_valid_element(i)) continue;
        auto at = s.get_multidimensional_index(i);
        if (rb + int(at[1]) < a.N) dst[ulong(at[1])*more.x + at[0]] = (float(sums[ulong(at[1])*a.M + at[0]])*32768*steps[at[1]].x + s[i]*steps[at[1]].y)*scales[at[0]];
    }
}

kernel void kernel_mp_share_middle(device const float * gate [[buffer(0)]], device const float * up [[buffer(1)]], device float * out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    out[i] = gate[i]/(1 + exp(-gate[i]))*up[i];
}
#endif
"""


def kernels():
    """The two products of museApart for a part of the rows: dst has more.x values for a token, not as many as there are rows."""
    out = KERNELS
    for name in ("kernel_mp_apart_matmul", "kernel_mp_apart_matmul_all"):
        first = builds.KERNELS.index(f"kernel void {name}(")
        body = builds.KERNELS[first:builds.KERNELS.index("\n}\n", first) + 3]
        body = replace_once(body, name + "(", name.replace("apart", "share") + "(")
        body = replace_once(body, "device float * dst [[buffer(7)]],", "device float * dst [[buffer(7)]], constant int2 & more [[buffer(8)]],")
        assert body.count("ulong(at[1])*a.M") == 2
        body = replace_once(body, "dst += ulong(rb)*a.M + ra;", "dst += ulong(rb)*more.x + ra;").replace("ulong(at[1])*a.M", "ulong(at[1])*more.x")
        out = replace_once(out, "\nkernel void kernel_mp_share_middle(", "\n" + body + "\nkernel void kernel_mp_share_middle(")
    return out


def tool(src, out):
    src, out = Path(src), Path(out)
    out.mkdir(parents=True, exist_ok=True)
    files = builds.patch_sources({name: (src / name).read_text() for name in builds.HASHES}, "museApartOnce")
    files[MATMUL] += kernels()
    (out / "layer.metal").write_text(join(MATMUL, files, src, {MATMUL}))
    from .t_muse_ane import FRAMEWORKS
    subprocess.run(["clang++", "-std=c++17", "-O2", "-fobjc-arc", Path(__file__).with_suffix(".mm"),
                    *(part for name in FRAMEWORKS for part in ("-framework", name)), "-o", out / "t_muse_layer"], check=True)
    return out / "t_muse_layer"


def data(model, inputs, out, layer):
    """The inputs, the Q4_K blocks and the exact results of a layer as files."""
    weights = Weights(model)
    x = np.concatenate([x for _, at, kind, x in records(inputs) if (at, kind) == (layer, 0)])
    if len(x) != 128:
        raise SystemExit(f"layer {layer} is not in the inputs")
    np.tile(x.astype(np.float32), (TOKENS//128, 1)).tofile(out / "x.bin")
    np.seterr(all="ignore")         # Apple's matrix product sets floating point flags without a reason
    whole = []
    for name in ("gate", "up", "down"):
        shape, kind, at = weights.tensors[f"blk.{layer}.ffn_{name}.weight"]
        weights.file.seek(weights.base + at)
        (out / f"{name}.bin").write_bytes(weights.file.read(shape[0]*shape[1]//256*144))
        whole.append(weights.rows(f"blk.{layer}.ffn_{name}.weight", shape[1])[0].astype(np.float32).T)
    gate, up = x @ whole[0], x @ whole[1]
    exact = (gate/(1 + np.exp(-gate))*up) @ whole[2]
    if not np.isfinite(exact).all():
        raise SystemExit("not a number")
    exact.astype(np.float64).tofile(out / "exact.bin")


def main(src, model, inputs, out, what, layer=5, splits=SPLITS):
    out = Path(out).resolve()
    program = tool(src, out)
    if what != "compile":
        data(model, inputs, out, int(layer))
    return subprocess.run([program, out, what, splits], text=True, capture_output=True)


if __name__ == "__main__":
    if not 6 <= len(sys.argv) <= 8 or sys.argv[5] not in ("compile", "run"):
        raise SystemExit(__doc__)
    done = main(*sys.argv[1:])
    print(done.stdout + done.stderr, end="")
    raise SystemExit(done.returncode)
