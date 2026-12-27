"""Optional: the Q6_K gate weights of build_t_profile_fine8:mix12 are unpacked once and kept as halves.

The gate kernel unpacks its weights again for every 64 tokens, with two waits per 32 inputs. The products stay the same
half precision ones, so this adds no rounding step; sums run over 256 inputs at once instead of 32 at a time.
Costs 4 MB for each of the mixes (the copy obeys the size limits of the other stored copies, else the old kernel runs).
mixWide: mix12 with it. finalWide: build_t_profile_best:final12 with it.
"""
from . import build_t_profile_best as best
from . import build_t_profile_fine8 as fine
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_prefill_v2 import MATMUL
from .build_t_prompt_streams import clone

PARTS = {"mixWide": (fine, "mix12"), "finalWide": (best, "final12")}
MODES = tuple(m + a for m in PARTS for a in ("", "Audit"))
HASHES = best.HASHES
STORE = r"""
#ifdef GGML_METAL_HAS_TENSOR
kernel void kernel_mp_half_store_q6_K(constant mp_int8_args & a [[buffer(0)]], device const block_q6_K * w [[buffer(1)]],
        device float * unused [[buffer(2)]], device half4x4 * out [[buffer(3)]],
        uint r [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    device const block_q6_K * row = w + ulong(r)*(a.K/256);
    if (lane == 0) unused[r] = 1;
    for (int i = lane; i < a.K/16; i += 32) {
        half4x4 p;
        dequantize_q6_K(row + i/16, short(i%16), p);
        out[ulong(r)*(a.K/16) + i] = p;
    }
}
#endif
"""


def apply(src):
    h, m = src[HOST], src[MATMUL]
    old = 'if (false && !mp_eight_weights(ctx, gate->src[0], "kernel_mp_int8_store_q6_K", e.gate, e.gate_scales)) return false;'
    h = replace_once(h, old, """{
        const auto * w = gate->src[0];
        const int dims[4] = {int(w->ne[0]), int(w->ne[1]), 0, 0};
        if (w->op == GGML_OP_NONE && !w->view_src && w->buffer && ggml_backend_buffer_get_usage(w->buffer) == GGML_BACKEND_BUFFER_USAGE_WEIGHTS && mp_late_pipeline(ctx, "kernel_mp_eight_gate_wide").pipeline)
            e.gate = mp_int8_stored((ggml_metal_buffer_t) w->buffer->context, w, mp_late_pipeline(ctx, "kernel_mp_half_store_q6_K"), dims, GGML_PAD(size_t(dims[1]), 64)*dims[0]*2);
    }""")
    h = replace_once(h, "const bool whole = e->gate.metal && mp_apart(op, mix) && mp_apart(op, op->src[1]) && mp_apart(op, e->copy) && op->ne[0] >= 256;",
                     "const bool whole = false, wide = e->gate.metal != nullptr;")
    h = replace_once(h, 'whole ? "kernel_mp_eight_gate8" : "kernel_mp_eight_gate"', 'wide ? "kernel_mp_eight_gate_wide" : "kernel_mp_eight_gate"')
    h = replace_once(h, "whole ? e->gate : ggml_metal_get_buffer_id(op->src[0]), 1)", "wide ? e->gate : ggml_metal_get_buffer_id(op->src[0]), 1)")
    at = m.index("kernel void kernel_mp_eight_gate(")
    body = m[at:m.index("\n}\n", at)]
    first, last = "        const device block_q6_K * row = ", "            mm.run(x, w, acc);\n        }\n"
    loop = body[body.index(first):body.index(last) + len(last)]
    gate = clone(m, "kernel_mp_eight_gate", "kernel_mp_eight_gate_wide", (
        ("device const block_q6_K * weights", "device half * weights"),
        (loop, "        auto w = tensor(weights + ulong(h*width + column)*kdim, dextents<int, 2>(kdim, 64), array<int, 2>({1, kdim}));\n"
               "        auto x = tensor(tokens + ulong(start)*kdim, dextents<int, 2>(kdim, count - start), array<int, 2>({1, kdim}));\n"
               "        auto acc = mm.get_destination_cooperative_tensor<decltype(x), decltype(w), float>();\n        mm.run(x, w, acc);\n"),
        ("    threadgroup half * unpacked = (threadgroup half *)scratch;\n", ""), ("    auto w = tensor(unpacked, dextents<int, 2>(32, 64));\n", ""),
        ("    auto b = tensor(tokens, dextents<int, 2>(kdim, count));\n", ""),
        ("mpp::tensor_ops::matmul2d_descriptor::mode::multiply_accumulate", "mpp::tensor_ops::matmul2d_descriptor::mode::multiply")))
    return {**src, HOST: h, MATMUL: m + "\n#ifdef GGML_METAL_HAS_TENSOR" + gate + "#endif\n" + STORE}


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    module, base = PARTS[mode.removesuffix("Audit")]
    return apply(module.patch_sources(raw, base + ("Audit" if mode.endswith("Audit") else "")))


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
