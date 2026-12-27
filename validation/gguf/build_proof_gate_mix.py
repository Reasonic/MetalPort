"""Keep Q6_K projected gates in the matmul layout through the ordered FP32 mix."""

from . import build_long_gate
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_prefill_v2 import MATMUL
from .build_short_q6 import HASHES

MODES = ("control", "proofGateMix")
KERNEL = "kernel_mp_gated_projection"
LOCAL = KERNEL + "_local_mix"

# All three cooperative tensors use the same descriptor and operand types.
# Never infer an element's matrix coordinates from its SIMD lane or register.
INIT = """    auto mixed = mm.get_destination_cooperative_tensor<decltype(b), decltype(w), float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < mixed.get_capacity(); ++i) {
        mixed[i] = 0.0f;
    }"""

MIX = """
        // Full tiles only. Hidden rows are interleaved by stream, not by feature.
        const ulong base = (ulong(start)*dims.w + h)*width + column;
        auto rows = tensor(hidden + base, dextents<int, 2>(64, batch),
                           array<int, 2>({1, width*dims.w}));
        auto state = mm.get_destination_cooperative_tensor<decltype(b), decltype(w), float>();
        state.load(rows);
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < acc.get_capacity(); ++i) {
            const float gate = acc[i];
            const float prob = 1.0f/(1.0f + exp(-gate));
            const float value = state[i];
            const float prev = mixed[i];
            mixed[i] = fma(value, prob, prev);
        }
        // The original barrier before the next unpacked tile protects the
        // final weight read. Nothing else reuses the weight scratch here.
    }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < mixed.get_capacity(); ++i) {
        mixed[i] = scale*mixed[i];
    }
    auto out = tensor(dst + ulong(start)*width + column, dextents<int, 2>(64, batch),
                      array<int, 2>({1, width}));
    mixed.store(out);
}"""


def _local_kernel(kernel):
    end = "            mm.run(x, w, acc);\n        }"
    if kernel.count(end) != 1 or kernel.count("acc.store(output);") != 1:
        raise ValueError("Unexpected projected gate loop")
    body = kernel[: kernel.index(end) + len(end)]
    body = replace_once(body, KERNEL, LOCAL)
    # MPP requires a device float tensor. The input is only passed to load().
    body = replace_once(body, "device const float4 * hidden", "device float * hidden")
    body = replace_once(body, "device float4 * dst", "device float * dst")
    body = replace_once(
        body, "    threadgroup float4 * gates = (threadgroup float4 *)scratch;\n", ""
    )
    return replace_once(body, "    float4 mixed[batch/8] = {};", INIT) + MIX


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = build_long_gate.patch_sources(raw, "longGateLaunch")
    if mode == "control":
        return src

    shader = src[MATMUL]
    first = shader.index(f"kernel void {KERNEL}(")
    kernel = shader[first : shader.index("\n}", first) + 2]
    src[MATMUL] = replace_once(shader, kernel, kernel + "\n\n" + _local_kernel(kernel))

    # Keep the previous shape/alias/capability checks and geometry. Incomplete
    # batches use the original kernel for the entire grid, including its tail.
    host = src[HOST]
    name = f'const char * name = "{KERNEL}";'
    first = host.index(name)
    scratch = "ggml_metal_encoder_set_threadgroup_memory_size(enc, 16384, 0);"
    original = host[first : host.index(scratch, first) + len(scratch)]
    launch = replace_once(
        original,
        name,
        f"""bool local_mix = mix->ne[1] % 64 == 0;
            const char * name = local_mix ? "{LOCAL}" : "{KERNEL}";""",
    )
    launch = replace_once(
        launch,
        "auto enc = ctx->enc;",
        f"""if (local_mix && (!pipeline.pipeline || ggml_metal_pipeline_max_theads_per_threadgroup(pipeline) < 128)) {{
                local_mix = false;
                name = "{KERNEL}";
                pipeline = ggml_metal_library_get_pipeline(ctx->lib, name);
                if (!pipeline.pipeline) pipeline = ggml_metal_library_compile_pipeline(ctx->lib, name, name, nullptr);
            }}
            auto enc = ctx->enc;""",
    )
    # 128 threads write one 16-element half tile each. No FP32 output scratch.
    launch = replace_once(
        launch, scratch, scratch.replace("16384", "local_mix ? 4096 : 16384")
    )
    src[HOST] = replace_once(host, original, launch)
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
