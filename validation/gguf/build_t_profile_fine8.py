"""Optional, NOT bit-exact: INT8 residual streams (build_t_profile_stream8) with the two harmful roundings repaired.

On real streams (run 121511) the mix was 2.9% off. The causes: the gate's INT8 inputs 2.1%, the mix reading INT8 streams
1.5%, gate weights 0.8%, the projection 0.6%. So:
mix12: the residual update also stores four more bits per value, and the mix, which needs no matrix unit, reads 12 bits.
  The projection still multiplies the upper 8. Gate products stay in half precision.
fine8: mix12, and the gate in INT8 with its inputs as two INT8 planes (about 15 bits). Both products are joined in INT32.
fine8Small: fine8 with build_t_profile_small8.
"""
from . import build_t_profile_small8 as small
from . import build_t_profile_stream8 as stream
from .build_fusion_v5 import NORM
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_prefill_v2 import MATMUL

PARTS = ("mix12", "fine8", "fine8Small")
MODES = tuple(m + a for m in PARTS for a in ("", "Audit"))
HASHES = stream.HASHES
INPUTS = r"""
#ifdef GGML_METAL_HAS_TENSOR
// x = scale*(first + second/254): two INT8 planes with one scale per row.
kernel void kernel_mp_eight_inputs(constant int4 & a [[buffer(0)]], device const float4 * x [[buffer(1)]], device char4 * first [[buffer(2)]],
        device float * scales [[buffer(3)]], device char4 * second [[buffer(4)]],
        uint r [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const int n = a.x/4;
    x += ulong(r)*n; first += ulong(r)*n; second += ulong(r)*n;
    float top = 0;
    for (int i = lane; i < n; i += 32) { const float4 m = abs(x[i]); top = max(top, max(max(m.x, m.y), max(m.z, m.w))); }
    top = simd_max(top);
    const float scale = top > 0 ? top/127 : 1, inv = 1/scale;
    if (lane == 0) scales[r] = scale;
    for (int i = lane; i < n; i += 32) {
        const float4 v = x[i]*inv, high = clamp(rint(v), -127.f, 127.f);
        first[i] = char4(high);
        second[i] = char4(clamp(rint((v - high)*254), -127.f, 127.f));
    }
}
#endif
"""


def every(text, old, new, count):
    if text.count(old) != count:
        raise ValueError(f"{text.count(old)} matches, not {count}: {old}")
    return text.replace(old, new)


def apply(src, planes):
    h, n, m = src[HOST], src[NORM], src[MATMUL]
    n = every(n, "        device float * steps [[buffer(10)]],\n", "        device float * steps [[buffer(10)]],\n        device ushort * low [[buffer(11)]],\n", 2)
    n = every(n, "    normalized[pos] = limit > 0 ? char4(clamp(rint(scaled*(127/limit)), -127.f, 127.f)) : char4(0);\n",
              "    // 12 bits: normalized holds the upper 8, low the rest, 0 to 15 for -8 to 7.\n"
              "    const float4 fine = limit > 0 ? clamp(rint(scaled*(2032/limit)), -2032.f, 2032.f) : float4(0), high = floor((fine + 8)/16);\n"
              "    const uint4 rest = uint4(fine - 16*high + 8);\n"
              "    normalized[pos] = char4(high);\n    low[pos] = ushort(rest.x | rest.y << 4 | rest.z << 8 | rest.w << 12);\n", 2)
    m = every(m, "float4(hidden[offset])*steps[ulong(t)*dims.w + h]",
              "(float4(hidden[offset]) + (float4((uint4(low[offset]) >> uint4(0, 4, 8, 12)) & 15u) - 8)/16)*steps[ulong(t)*dims.w + h]", 2)
    m = replace_once(m, "        constant float & scale,\n        device const float * steps,", "        constant float & scale,\n        device const float * steps,\n        device const ushort * low [[buffer(9)]],")
    m = replace_once(m, "device const float4 * ws [[buffer(8)]],\n", "device const float4 * ws [[buffer(8)]],\n        device const ushort * low [[buffer(9)]], device int8_t * second [[buffer(10)]],\n")
    h = replace_once(h, "    struct mp_eight { const ggml_tensor * copy; size_t steps;",
                     "    struct mp_eight { size_t low() const { return steps + GGML_PAD(size_t(ggml_nrows(copy))*sizeof(float), 256); } const ggml_tensor * copy; size_t steps;")
    h = replace_once(h, "        ggml_metal_encoder_set_buffer(enc, steps, 10);\n", """        ggml_metal_encoder_set_buffer(enc, steps, 10);
        auto low = ggml_metal_get_buffer_id(mul);
        low.offs += ctx->mp_eights.back().low();
        ggml_metal_encoder_set_buffer(enc, low, 11);
""")
    h = replace_once(h, "                ggml_metal_encoder_set_buffer(enc, at(x, e->steps), 6);\n", "                ggml_metal_encoder_set_buffer(enc, at(x, e->steps), 6);\n                ggml_metal_encoder_set_buffer(enc, at(x, e->low()), 9);\n")
    if planes:
        m += INPUTS
        m = replace_once(m, "        mm.run(x, w, acc);\n        threadgroup_barrier(mem_flags::mem_threadgroup);\n        acc.store(tensor((threadgroup int *)gates",
                         "        mm.run(x, w, acc);\n        mm.run(x2, w, acc2);\n        #pragma clang loop unroll(full)\n"
                         "        for (ushort i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = acc[i]*254 + acc2[i]; // at most 1.1e9\n"
                         "        threadgroup_barrier(mem_flags::mem_threadgroup);\n        acc.store(tensor((threadgroup int *)gates")
        m = replace_once(m, "        auto acc = mm.get_destination_cooperative_tensor<decltype(x), decltype(w), int>();\n",
                         "        auto acc = mm.get_destination_cooperative_tensor<decltype(x), decltype(w), int>();\n        auto acc2 = mm.get_destination_cooperative_tensor<decltype(x), decltype(w), int>();\n")
        m = replace_once(m, "    float4 mixed[batch/8] = {};\n    for (int h = 0; h < dims.w; ++h) {\n        auto w = tensor(weights",
                         "    auto x2 = tensor(second + ulong(start)*kdim, dextents<int, 2>(kdim, count - start), array<int, 2>({1, kdim}));\n"
                         "    float4 mixed[batch/8] = {};\n    for (int h = 0; h < dims.w; ++h) {\n        auto w = tensor(weights")
        m = replace_once(m, "exp(-float4(gates[i*128 + lane])*row*xs[t])", "exp(-float4(gates[i*128 + lane])*(row*(xs[t]/254)))")
        h = replace_once(h, '                    mp_int8_round(ctx, "kernel_mp_int8_inputs", ggml_metal_get_buffer_id(op->src[1]), ggml_metal_get_buffer_id(op), at(ggml_metal_get_buffer_id(op), inputs), dims[0], dims[2]);\n',
                         '                    ggml_metal_encoder_set_buffer(enc, at(ggml_metal_get_buffer_id(op), inputs), 4);\n'
                         '                    mp_int8_round(ctx, "kernel_mp_eight_inputs", ggml_metal_get_buffer_id(op->src[1]), ggml_metal_get_buffer_id(op), at(ggml_metal_get_buffer_id(op), 2*inputs), dims[0], dims[2]);\n')
        h = replace_once(h, "ggml_metal_encoder_set_buffer(enc, at(ggml_metal_get_buffer_id(op), inputs), 7);",
                         "ggml_metal_encoder_set_buffer(enc, at(ggml_metal_get_buffer_id(op), 2*inputs), 7);\n                    ggml_metal_encoder_set_buffer(enc, at(ggml_metal_get_buffer_id(op), inputs), 10);")
        h = replace_once(h, '"kernel_mp_eight_gate8", "kernel_mp_int8_store_q8_0"', '"kernel_mp_eight_gate8", "kernel_mp_eight_inputs", "kernel_mp_int8_store_q8_0"')
    return {**src, HOST: h, NORM: n, MATMUL: m}


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    part, audit = mode.removesuffix("Audit"), "Audit" if mode.endswith("Audit") else ""
    planes = part != "mix12"
    src = apply(stream.patch_sources(raw, "stream8" + ("Gate" if planes else "") + audit), planes)
    return small.apply(src) if part == "fine8Small" else src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
