"""Where does the time of a large Q4_K product go on the matrix unit? Kernels only, no model.

usage: python -m validation.gguf.t_muse_probe METAL_SRC FOLDER compile|rate|tiles
METAL_SRC is ggml/src/ggml-metal of the pinned source. compile starts no GPU work. rate uses the GPU for about 15 s and 0.5 GB.
tiles runs only the lines with different numbers of tokens, about 7 s.

The probes add one cost at a time, for INT8, half and float inputs:
  unit      the multiply alone: weights unpacked once, always the same small piece of the inputs
  inputs    the real inputs are read
  unpack    and the weights are unpacked for every step
  tokens256, tokens512  unpack with 256 or 512 instead of 128 tokens for each unpacked piece of the weights
  steps     and every block of 256 columns is scaled on its own, as museWide does (INT8 only)
Every line that reads the real inputs runs with two walks over the output. "tokens first" is what stock does: neighbouring
threadgroups work on other tokens, so each reads its own inputs. With "rows first" they share the tokens and read the same
inputs at about the same time, and only the small weights differ. The sums are the same in both.
"""
import subprocess
import sys
from pathlib import Path

from . import build_t_muse as muse
from .build_prefill_v2 import MATMUL
from .t_muse_kernel import join

PROBE = r"""
#ifdef GGML_METAL_HAS_TENSOR
// a.unused = 1: rows first.
template<typename X, typename W, typename C, int COLS, bool READ, bool UNPACK, bool STEPS, int TOKENS = 128>
kernel void kernel_mp_probe(constant mp_int8_args & a [[buffer(0)]], device const uchar * w [[buffer(1)]], device X * x [[buffer(2)]],
        device const float2 * steps [[buffer(3)]], device float * dst [[buffer(4)]], threadgroup W * codes [[threadgroup(0)]],
        uint2 tg [[threadgroup_position_in_grid]], ushort t [[thread_index_in_threadgroup]]) {
    using mpp::tensor_ops::matmul2d;
    using mpp::tensor_ops::matmul2d_descriptor;
    const uint across = (uint(a.N) + TOKENS - 1)/TOKENS, down = uint(a.M)/64, slot = tg.y*across + tg.x;
    const int ra = (a.unused ? slot%down : tg.y)*64, rb = (a.unused ? slot/down : tg.x)*TOKENS, blocks = a.K/256;
    matmul2d<matmul2d_descriptor(TOKENS, 64, COLS, false, true, true, STEPS ? matmul2d_descriptor::mode::multiply : matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<4>> mm;
    device const block_q4_K * mine = (device const block_q4_K *) w + ulong(ra + t/2)*blocks;
    auto weights = tensor(codes, dextents<int, 2>(COLS, 64));
    auto shape = tensor(x, dextents<int, 2>(COLS, a.N), array<int, 2>({1, a.K}));
    auto c = mm.template get_destination_cooperative_tensor<decltype(shape), decltype(weights), C>();
    float sum[128] = {};
    for (ushort i = 0; i < c.get_capacity(); ++i) if (c.is_valid_element(i)) c[i] = 0;
    for (int k = 0; k < a.K; k += COLS) {
        if (UNPACK || k == 0) {
            device const block_q4_K & p = mine[k/256];
            const float d = float(p.d)*(p.scales[0] & 63), m = float(p.dmin)*(p.scales[4] & 63);
            device const uint * packed = (device const uint *)(p.qs + k%256/2) + t%2*(COLS/16);
            threadgroup W * out = codes + t/2*COLS + t%2*(COLS/2);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            FOR_UNROLL (int v = 0; v < COLS/16; ++v) {
                const uchar4 lo = as_type<uchar4>(packed[v] & 0x0f0f0f0fu), hi = as_type<uchar4>((packed[v] >> 4) & 0x0f0f0f0fu);
                FOR_UNROLL (short j = 0; j < 4; ++j) {
                    out[8*v + 2*j]     = is_same<W, half>::value ? W(d*float(lo[j]) - m) : W(int(lo[j]) - 8);
                    out[8*v + 2*j + 1] = is_same<W, half>::value ? W(d*float(hi[j]) - m) : W(int(hi[j]) - 8);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        auto inputs = tensor(x + (READ ? k + ulong(rb)*a.K : 0), dextents<int, 2>(COLS, READ ? a.N - rb : TOKENS), array<int, 2>({1, a.K}));
        mm.run(inputs, weights, c);
        if (STEPS) {
            #pragma clang loop unroll(full)
            for (ushort i = 0; i < c.get_capacity(); ++i) if (i < 128 && c.is_valid_element(i)) {
                const float2 s = steps[ulong(rb + c.get_multidimensional_index(i)[1])*blocks + k/256];
                sum[i] += s.x*float(c[i]) + s.y;
            }
        }
    }
    for (ushort i = 0; i < c.get_capacity(); ++i) if (i < 128 && c.is_valid_element(i)) {
        auto at = c.get_multidimensional_index(i);
        dst[ulong(rb + at[1])*a.M + ra + at[0]] = STEPS ? sum[i] : float(c[i]);
    }
}
typedef decltype(kernel_mp_probe<half, half, float, 128, true, true, false>) mp_probe_t;
@INSTANCES@
#endif
"""
INPUTS = {"int8": ("int8_t", "int8_t", "int", 256), "half": ("half", "half", "float", 128), "float": ("float", "half", "float", 128)}
STAGES = {"unit": "false, false, false", "inputs": "true, false, false", "unpack": "true, true, false", "steps": "true, true, true"}

def probe():
    lines = []
    for name, (x, w, c, cols) in INPUTS.items():
        for stage, flags in STAGES.items():
            if stage != "steps" or name == "int8":
                lines.append(f'template [[host_name("probe_{name}_{stage}")]] kernel mp_probe_t kernel_mp_probe<{x}, {w}, {c}, {cols}, {flags}>;')
    for tokens in (256, 512):       # each unpacked weight serves more tokens
        for name, (x, w, c, cols) in INPUTS.items():
            lines.append(f'template [[host_name("probe_{name}_tokens{tokens}")]] kernel mp_probe_t kernel_mp_probe<{x}, {w}, {c}, {cols}, true, true, false, {tokens}>;')
    # The kernels differ in the types of their pointers, so each one gets its own signature.
    text = "\n".join(line.replace("mp_probe_t", f"decltype(kernel_mp_probe<{line.split('kernel_mp_probe<')[1].rstrip('>;')}>)") for line in lines)
    return PROBE.replace("@INSTANCES@", text)


def write(src, out):
    raw = {name: (src / name).read_text() for name in muse.HASHES}
    out.mkdir(parents=True, exist_ok=True)
    exact, wide = muse.patch_sources(dict(raw), "museExact"), muse.patch_sources(dict(raw), "museWide")
    pair = lambda: muse.pair(dict(exact), limit=1 << 30)        # also for the shape where it was slower
    files = {"stock0": exact, "stock1": muse.walk(dict(exact)), "pair0": pair(), "pair1": muse.walk(pair()),
             "wide0": wide, "wide1": muse.walk_wide(dict(wide)), "probe": {**wide, MATMUL: wide[MATMUL] + probe()}}
    for name, one in files.items():
        (out / f"{name}.metal").write_text(join(MATMUL, one, src, {MATMUL}))


def main(src, out, what):
    src, out = Path(src), Path(out)
    write(src, out)
    subprocess.run(["clang++", "-std=c++17", "-O2", "-fobjc-arc", Path(__file__).with_name("t_muse_probe.mm"), "-framework", "Foundation",
                    "-framework", "Metal", "-o", out / "t_muse_probe"], check=True)
    return subprocess.run([out / "t_muse_probe", out, what], text=True, capture_output=True)


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[3] not in ("compile", "rate", "tiles"):
        raise SystemExit(__doc__)
    done = main(*sys.argv[1:])
    print(done.stdout + done.stderr, end="")
    raise SystemExit(done.returncode)
