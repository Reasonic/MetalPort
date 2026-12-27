"""Exact: two more prompt products read weights unpacked once into device memory.

stageGate: the Q6_K 256 -> 4 x 2048 gate that is folded into the stream mix. Its product is
never stored, so the space ggml reserved for it holds the unpacked weights. Tiles of
32 tokens x 128 outputs.
stageWide: Q8_0 projections with many outputs and either long inputs (4096 -> 2048) or
short ones (512 -> 2048). Scratch space behind the output, 16 MB for the largest.
stageRoute: F32 projections with few outputs (2048 -> 256 routes, 2048 -> 1 gate).
fastColumns: IM2COL of one-dimensional windows of four. The stock kernel starts a threadgroup per output row.
The order of sums is unchanged, so are the bits. The prompt* modes add parts to slimStage_lateBoth: one each, all but
stageWide in promptAll. stageWide made real prompts 1.2% slower although it won alone in the probe.
promptExact holds only the parts that proved themselves (fastColumns).
"""
from . import build_t_prompt_exact as exact
from . import build_t_prompt_late as late
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_prefill_v2 import MATMUL

BUFFER, HASHES = exact.BUFFER, exact.HASHES
PARTS = ("stageGate", "stageWide", "stageRoute", "fastColumns")
MODES = tuple(m + a for m in ("stageGate", "stageWide", "stageRoute", "fastColumns", "stageBoth", "promptGate", "promptWide", "promptRoute", "promptColumns", "promptExact", "promptAll") for a in ("", "Audit"))

GATE_SHADER = r"""
kernel void kernel_mp_stage_gate_expand(device const block_q6_K * w [[buffer(1)]], device half4x4 * out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    half4x4 tile;
    dequantize_q6_K(w + i/16, short(i%16), tile);
    out[i] = tile;
}
// kernel_mp_gated_projection with weights from device memory and all inputs in one run.
kernel void kernel_mp_stage_gate(constant int4 & dims [[buffer(0)]], device half * wide [[buffer(1)]], device float * tokens [[buffer(2)]],
        device const float4 * hidden [[buffer(3)]], device float4 * dst [[buffer(4)]], constant float & scale [[buffer(5)]],
        threadgroup float * scratch [[threadgroup(0)]], uint2 tile [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_threadgroup]]) {
    constexpr int T = 32, F = 128, KS = 256, NT = 128, EACH = T*F/4/NT;
    using mpp::tensor_ops::matmul2d;
    using mpp::tensor_ops::matmul2d_descriptor;
    const int K = dims.x, width = dims.y, count = dims.z, start = tile.x*T, column = tile.y*F;
    threadgroup float4 * gates = (threadgroup float4 *)scratch;
    matmul2d<matmul2d_descriptor(T, F, static_cast<int>(dynamic_extent), false, true, true,
        matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroups<4>> mm;
    auto shape = tensor(tokens, dextents<int, 2>(KS, T), array<int, 2>({1, K}));
    auto shapew = tensor(wide, dextents<int, 2>(KS, F), array<int, 2>({1, K}));
    auto acc = mm.get_destination_cooperative_tensor<decltype(shape), decltype(shapew), float>();
    float4 mixed[EACH] = {};
    for (int h = 0; h < dims.w; ++h) {
        FOR_UNROLL (ushort i = 0; i < acc.get_capacity(); ++i) if (acc.is_valid_element(i)) acc[i] = 0;
        for (int k = 0; k < K; k += KS) {
            auto x = tensor(tokens + ulong(start)*K + k, dextents<int, 2>(KS, count - start), array<int, 2>({1, K}));
            auto w = tensor(wide + ulong(h*width + column)*K + k, dextents<int, 2>(KS, F), array<int, 2>({1, K}));
            mm.run(x, w, acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        acc.store(tensor(scratch, dextents<int, 2>(F, T)));
        threadgroup_barrier(mem_flags::mem_threadgroup);
        FOR_UNROLL (int i = 0; i < EACH; ++i) {
            const int at = i*NT + lane, t = start + at/(F/4);
            if (t < count) {
                const float4 prob = 1.0f/(1.0f + exp(-gates[at]));
                mixed[i] = fma(hidden[(ulong(t)*dims.w + h)*(width/4) + column/4 + at%(F/4)], prob, mixed[i]);
            }
        }
    }
    FOR_UNROLL (int i = 0; i < EACH; ++i) {
        const int at = i*NT + lane, t = start + at/(F/4);
        if (t < count) dst[ulong(t)*(width/4) + column/4 + at%(F/4)] = scale*mixed[i];
    }
}
"""

GATE_LAUNCH = r"""
            if (dims[0] % 256 == 0 && dims[1] % 128 == 0 && dims[2] >= 1024 && uintptr_t(op->data) % 16 == 0 && !op->view_src &&
                ggml_nbytes(op) >= size_t(dims[0])*op->ne[0]*sizeof(ggml_fp16_t)) {
                auto get = [&](const char * name) {
                    auto p = ggml_metal_library_get_pipeline(ctx->lib, name);
                    return p.pipeline ? p : ggml_metal_library_compile_pipeline(ctx->lib, name, name, nullptr);
                };
                auto expand = get("kernel_mp_stage_gate_expand"), run = get("kernel_mp_stage_gate");
                if (expand.pipeline && run.pipeline && ggml_metal_pipeline_max_theads_per_threadgroup(run) >= 128) {
                    ggml_metal_encoder_set_pipeline(enc, expand);
                    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[0]), 1);
                    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op), 2);
                    ggml_metal_encoder_dispatch_threadgroups(enc, int(int64_t(dims[0])*op->ne[0]/2048), 1, 1, 128, 1, 1);
                    ggml_metal_encoder_memory_barrier(enc);
                    ggml_metal_encoder_set_pipeline(enc, run);
                    ggml_metal_encoder_set_bytes(enc, dims, sizeof(dims), 0);
                    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op), 1);
                    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[1]), 2);
                    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(mix->src[0]), 3);
                    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(mix), 4);
                    ggml_metal_encoder_set_bytes(enc, &scale, sizeof(scale), 5);
                    ggml_metal_encoder_set_threadgroup_memory_size(enc, 16384, 0);
                    ggml_metal_encoder_dispatch_threadgroups(enc, (dims[2] + 31)/32, dims[1]/128, 1, 128, 1, 1);
                    ctx->count_fusions(fusion);
                    @TRACE@
                    return n;
                }
            }
"""

WIDE_SHADER = r"""
template [[host_name("kernel_mp_stage_long")]] kernel mp_slim_t kernel_mp_slim<128, 128, 8, 32, true>;
template [[host_name("kernel_mp_stage_short")]] kernel mp_slim_t kernel_mp_slim<64, 128, 4, 32, true>;
"""
WIDE_RULE = r"""
static size_t mp_stage_bytes(const ggml_tensor * op) {
    if (op->op != GGML_OP_MUL_MAT || op->type != GGML_TYPE_F32 || !op->src[0] || !op->src[1] || op->src[2]) return 0;
    const auto * w = op->src[0], * x = op->src[1];
    if (w->type != GGML_TYPE_Q8_0 || x->type != GGML_TYPE_F32 || !ggml_is_matrix(w) || !ggml_is_matrix(x) || !ggml_is_matrix(op) ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(x) || !ggml_is_contiguous(op) || w->ne[0] != x->ne[0] || op->ne[0] != w->ne[1] ||
        op->ne[1] != x->ne[1] || ggml_prec_get_src(op, 1) != GGML_PREC_UNDEFINED || w->ne[1] < 1024 || w->ne[1] > 4096 || w->ne[1] % 128 ||
        x->ne[1] < 1024 || x->ne[1] > 65536 || w->ne[0] % 64 || w->ne[0] < 256 || w->ne[0] > 8192 || (w->ne[0] > 1024 && w->ne[0] < 4096)) return 0;
    return 16 + w->ne[0]*w->ne[1]*sizeof(ggml_fp16_t);
}
"""
WIDE_LAUNCH = r"""
static bool mp_stage_encode(ggml_metal_op_t ctx, const ggml_tensor * op) {
    const size_t bytes = mp_stage_bytes(op);
    if (!bytes || !ggml_metal_device_get_props(ctx->dev)->has_tensor || uintptr_t(op->src[0]->data)%2 || uintptr_t(op->src[1]->data)%16 || !op->buffer ||
        ggml_backend_buft_get_alloc_size(ggml_backend_buffer_get_type(op->buffer), op) < ggml_nbytes(op) + bytes) return false;
    auto get = [&](const char * name) {
        auto p = ggml_metal_library_get_pipeline(ctx->lib, name);
        return p.pipeline ? p : ggml_metal_library_compile_pipeline(ctx->lib, name, name, nullptr);
    };
    struct { int K, M, N, base; } args = { int(op->src[0]->ne[0]), int(op->src[0]->ne[1]), int(op->src[1]->ne[1]), 0 };
    const bool big = args.K >= 4096;
    auto expand = get("kernel_mp_slim_expand"), run = get(big ? "kernel_mp_stage_long" : "kernel_mp_stage_short");
    if (!expand.pipeline || !run.pipeline || ggml_metal_pipeline_max_theads_per_threadgroup(run) < (big ? 256 : 128)) return false;
    auto enc = ctx->enc;
    auto wide = ggml_metal_get_buffer_id(op);
    wide.offs = GGML_PAD(wide.offs + ggml_nbytes(op), 16);
    ggml_metal_encoder_set_pipeline(enc, expand);
    ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer(enc, wide, 2);
    ggml_metal_encoder_dispatch_threadgroups(enc, int(int64_t(args.K)*args.M/2048), 1, 1, 128, 1, 1);
    ggml_metal_encoder_memory_barrier(enc);
    ggml_metal_encoder_set_pipeline(enc, run);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op), 3);
    ggml_metal_encoder_set_buffer(enc, wide, 4);
    ggml_metal_encoder_set_threadgroup_memory_size(enc, 8192, 0);
    ggml_metal_encoder_dispatch_threadgroups(enc, (args.N + 127)/128, args.M/(big ? 128 : 64), 1, big ? 256 : 128, 1, 1);
    @TRACE@
    return true;
}
"""

ROUTE_SHADER = r"""
kernel void kernel_mp_stage_route_expand(device const float4 * w [[buffer(1)]], device half4 * out [[buffer(2)]], uint i [[thread_position_in_grid]]) {
    out[i] = half4(w[i]);
}
template [[host_name("kernel_mp_stage_route_wide")]] kernel mp_slim_t kernel_mp_slim<@RW@, true>;
"""
ROUTE_RULE = r"""
static size_t mp_route_bytes(const ggml_tensor * op) {
    if (op->op != GGML_OP_MUL_MAT || op->type != GGML_TYPE_F32 || !op->src[0] || !op->src[1] || op->src[2]) return 0;
    const auto * w = op->src[0], * x = op->src[1];
    if (w->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 || !ggml_is_matrix(w) || !ggml_is_matrix(x) || !ggml_is_matrix(op) ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(x) || !ggml_is_contiguous(op) || w->ne[0] != x->ne[0] || op->ne[0] != w->ne[1] ||
        op->ne[1] != x->ne[1] || ggml_prec_get_src(op, 1) != GGML_PREC_UNDEFINED || (w->ne[1] != 1 && w->ne[1] != 256) ||
        x->ne[1] < 1024 || x->ne[1] > 65536 || w->ne[0] % 256 || w->ne[0] < 1024 || w->ne[0] > 8192) return 0;
    return 16 + w->ne[0]*GGML_PAD(w->ne[1], 8)*sizeof(ggml_fp16_t);
}
"""
ROUTE_LAUNCH = r"""
static bool mp_route_encode(ggml_metal_op_t ctx, const ggml_tensor * op) {
    const size_t bytes = mp_route_bytes(op);
    if (!bytes || !ggml_metal_device_get_props(ctx->dev)->has_tensor || uintptr_t(op->src[0]->data)%16 || uintptr_t(op->src[1]->data)%16 || !op->buffer ||
        ggml_backend_buft_get_alloc_size(ggml_backend_buffer_get_type(op->buffer), op) < ggml_nbytes(op) + bytes) return false;
    auto get = [&](const char * name) {
        auto p = ggml_metal_library_get_pipeline(ctx->lib, name);
        return p.pipeline ? p : ggml_metal_library_compile_pipeline(ctx->lib, name, name, nullptr);
    };
    struct { int K, M, N, base; } args = { int(op->src[0]->ne[0]), int(op->src[0]->ne[1]), int(op->src[1]->ne[1]), 0 };
    const bool one = args.M == 1;
    const int rows = one ? @OR@ : @WR@, tokens = one ? @OT@ : @WT@, threads = 32*(one ? @OS@ : @WS@);
    auto expand = get("kernel_mp_stage_route_expand"), run = get(one ? "kernel_mp_slim_tail_staged" : "kernel_mp_stage_route_wide");
    if (!expand.pipeline || !run.pipeline || ggml_metal_pipeline_max_theads_per_threadgroup(run) < threads) return false;
    auto enc = ctx->enc;
    auto wide = ggml_metal_get_buffer_id(op);
    wide.offs = GGML_PAD(wide.offs + ggml_nbytes(op), 16);
    ggml_metal_encoder_set_pipeline(enc, expand);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer(enc, wide, 2);
    ggml_metal_encoder_dispatch_threadgroups(enc, args.K*args.M/256, 1, 1, 64, 1, 1);
    ggml_metal_encoder_memory_barrier(enc);
    ggml_metal_encoder_set_pipeline(enc, run);
    ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[1]), 2);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op), 3);
    ggml_metal_encoder_set_buffer(enc, wide, 4);
    ggml_metal_encoder_set_threadgroup_memory_size(enc, 4096, 0);
    ggml_metal_encoder_dispatch_threadgroups(enc, (args.N + tokens - 1)/tokens, (args.M + rows - 1)/rows, 1, threads, 1, 1);
    @TRACE@
    return true;
}
"""

COLUMN_SHADER = r"""
kernel void kernel_mp_columns4(constant int4 & dims [[buffer(0)]], constant ulong & stride [[buffer(1)]], device const float * x [[buffer(2)]],
        device float4 * out [[buffer(3)]], uint2 at [[thread_position_in_grid]]) {
    device const float * row = x + ulong(at.y)*stride;
    FOR_UNROLL (int j = 0; j < 8; ++j) {
        const int t = int(at.x)*8 + j;
        if (t < dims.x) out[ulong(at.y)*dims.x + t] = float4(row[t], row[t + dims.y], row[t + 2*dims.y], row[t + 3*dims.y]);
    }
}
"""
COLUMN_LAUNCH = r"""
    if (!is_2D && KW == 4 && IC == 1 && s0 == 1 && p0 == 0 && d0 > 0 && op->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32 &&
        op->src[1]->nb[0] == 4 && ggml_is_contiguous(op) && int64_t(OW) + 3*int64_t(d0) <= IW && uintptr_t(op->data) % 16 == 0) {
        const char * name = "kernel_mp_columns4";
        auto p = ggml_metal_library_get_pipeline(lib, name);
        if (!p.pipeline) p = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
        if (p.pipeline) {
            int dims[4] = {OW, d0, N, 0};
            ggml_metal_encoder_set_pipeline(enc, p);
            ggml_metal_encoder_set_bytes(enc, dims, sizeof(dims), 0);
            ggml_metal_encoder_set_bytes(enc, (void *) &ofs0, sizeof(ofs0), 1);
            ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[1]), 2);
            ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op), 3);
            ggml_metal_encoder_dispatch_threadgroups(enc, (OW + 511)/512, N, 1, 64, 1, 1);
            @TRACE@
            return 1;
        }
    }
"""


def apply(src, parts, audit):
    if "stageGate" in parts:
        src[MATMUL] += "\n#ifdef GGML_METAL_HAS_TENSOR" + GATE_SHADER + "#endif\n"
        mark = "            float scale = ggml_get_op_params_f32(mix, 0);\n            ggml_metal_encoder_set_pipeline(enc, pipeline);"
        trace = r'std::fprintf(stderr, "MPTRACE STAGEGATE %d %d %d\n", dims[0], dims[1], dims[2]);' if audit else ""
        src[HOST] = replace_once(src[HOST], mark, mark.replace("            ggml_metal_encoder_set_pipeline(enc, pipeline);", "") + GATE_LAUNCH.replace("@TRACE@", trace).lstrip("\n") +
                                 "            ggml_metal_encoder_set_pipeline(enc, pipeline);")
    if "stageWide" in parts:
        src[MATMUL] += "\n#ifdef GGML_METAL_HAS_TENSOR" + WIDE_SHADER + "#endif\n"
        trace = r'std::fprintf(stderr, "MPTRACE STAGEWIDE %d %d %d\n", args.K, args.M, args.N);' if audit else ""
        mark = "static int ggml_metal_op_mul_mat_impl("
        src[HOST] = replace_once(src[HOST], mark, WIDE_RULE + WIDE_LAUNCH.replace("@TRACE@", trace) + mark)
        mark = "        if (mp_slim_encode(ctx, op)) return 1;\n"
        src[HOST] = replace_once(src[HOST], mark, mark + "        if (mp_stage_encode(ctx, op)) return 1;\n")
        mark = "static size_t ggml_backend_metal_buffer_type_get_alloc_size("
        src[BUFFER] = replace_once(src[BUFFER], mark, WIDE_RULE + mark)
        mark = "    // some operations require additional memory for fleeting data:"
        src[BUFFER] = replace_once(src[BUFFER], mark, "    res += mp_stage_bytes(tensor);\n" + mark)
    if "stageRoute" in parts:
        wide, one = (32, 32, 1, 64), (8, 32, 1, 64)   # one uses the tail kernel of slimStage
        shader = ROUTE_SHADER.replace("@RW@", ", ".join(map(str, wide)))
        src[MATMUL] += "\n#ifdef GGML_METAL_HAS_TENSOR" + shader + "#endif\n"
        launch = ROUTE_LAUNCH.replace("@TRACE@", r'std::fprintf(stderr, "MPTRACE STAGEROUTE %d %d %d\n", args.K, args.M, args.N);' if audit else "")
        for key, shape in (("W", wide), ("O", one)):
            for name, value in zip("RTS", shape):
                launch = launch.replace(f"@{key}{name}@", str(value))
        mark = "static int ggml_metal_op_mul_mat_impl("
        src[HOST] = replace_once(src[HOST], mark, ROUTE_RULE + launch + mark)
        mark = "        if (mp_slim_encode(ctx, op)) return 1;\n"
        src[HOST] = replace_once(src[HOST], mark, mark + "        if (mp_route_encode(ctx, op)) return 1;\n")
        mark = "static size_t ggml_backend_metal_buffer_type_get_alloc_size("
        src[BUFFER] = replace_once(src[BUFFER], mark, ROUTE_RULE + mark)
        mark = "    // some operations require additional memory for fleeting data:"
        src[BUFFER] = replace_once(src[BUFFER], mark, "    res += mp_route_bytes(tensor);\n" + mark)
    if "fastColumns" in parts:
        src[MATMUL] += COLUMN_SHADER
        mark = "    auto pipeline = ggml_metal_library_get_pipeline_im2col(lib, op);"
        trace = r'std::fprintf(stderr, "MPTRACE COLUMNS %d %d %d\n", OW, d0, N);' if audit else ""
        src[HOST] = replace_once(src[HOST], mark, COLUMN_LAUNCH.replace("@TRACE@", trace).lstrip("\n") + "\n" + mark)
    return src


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    audit, name = mode.endswith("Audit"), mode.removesuffix("Audit")
    tail = "Audit" if audit else ""
    src = (late.patch_sources(raw, "slimStage_lateBoth" + tail) if name.startswith("prompt")
           else exact.patch_sources(raw, "slimStage" + tail))
    parts = {"stageBoth": PARTS[:2], "promptGate": PARTS[:1], "promptWide": PARTS[1:2], "promptRoute": PARTS[2:3], "promptColumns": PARTS[3:],
             "promptExact": PARTS[3:], "promptAll": ("stageGate", "stageRoute", "fastColumns")}.get(name, (name,))
    return apply(src, parts, audit)


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
