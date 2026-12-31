"""Optional, NOT bit-exact: fewer trips to memory between the products of a long Muse prompt. For the M5, on top of build_t_unit_share.

While three workers share the memory of an M5, a step that only moves numbers gets about 60 GB/s. The norms alone moved 300 MB per layer and
1,024 tokens, a seventh of all that the GPU read and wrote. Here five nodes become one kernel: the norm after a block, its weights, the sum with
the residual, and the norm before the next block with its weights. It reads each value once. The result for the next block is in 16 bits,
because only products read it, and they round it to 8 bits anyway. The residual itself stays in 32 bits.
llama.cpp often gives the result the memory of an input. So each token's row starts where it would in 32 bits, and covers only values of the
same token, which the kernel has read by then. The kernels of build_t_muse_apart that read this have names ending in _spread.
It applies when every reader of the result is a product of build_t_muse_apart.
"""
from .build_moe import replace_once
from .build_prefill import HOST
from .build_prefill_v2 import MATMUL

KERNELS = r"""
#ifdef GGML_METAL_HAS_TENSOR
struct mp_norms_args { int K, lanes; float after, before; };
// One threadgroup for a token. A lane keeps its values between the three steps, so nothing is read twice.
kernel void kernel_mp_unit_norms(constant mp_norms_args & a [[buffer(0)]], device const float4 * raw [[buffer(1)]], device const float4 * after [[buffer(2)]],
        device const float4 * residual [[buffer(3)]], device const float4 * before [[buffer(4)]], device float4 * sum [[buffer(5)]], device half4 * dst [[buffer(6)]],
        threadgroup float * totals [[threadgroup(0)]], uint n [[threadgroup_position_in_grid]], ushort at [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]], ushort group [[simdgroup_index_in_threadgroup]], ushort groups [[simdgroups_per_threadgroup]]) {
    const ulong row = ulong(n)*(a.K/4);
    raw += row; residual += row; sum += row; dst += 2*row;
    float4 x[4];
    float total = 0;
    FOR_UNROLL (short i = 0; i < 4; ++i) { x[i] = raw[i*a.lanes + at]; total += dot(x[i], x[i]); }
    total = simd_sum(total);
    if (lane == 0) totals[group] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    total = simd_sum(lane < groups ? totals[lane] : 0.0f);
    const float first = 1/sqrt(total/a.K + a.after);
    total = 0;
    FOR_UNROLL (short i = 0; i < 4; ++i) { x[i] = x[i]*first*after[i*a.lanes + at] + residual[i*a.lanes + at]; total += dot(x[i], x[i]); }
    total = simd_sum(total);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0) totals[group] = total;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    total = simd_sum(lane < groups ? totals[lane] : 0.0f);
    const float second = 1/sqrt(total/a.K + a.before);
    FOR_UNROLL (short i = 0; i < 4; ++i) {
        sum[i*a.lanes + at] = x[i];
        dst[i*a.lanes + at] = half4(clamp(x[i]*second*before[i*a.lanes + at], -65000.f, 65000.f));
    }
}
// 16-bit values that the kernels for 32 bits can read.
struct mp_thin_values {
    device const half * p;
    float operator[](long i) const thread { return p[i]; }
    thread mp_thin_values & operator+=(ulong n) thread { p += n; return *this; }
};
#endif
"""
HOST_CODE = r"""// The norm after a block, its sum with the residual and the norm before the next block. Returns the number of nodes, or 0.
struct mp_norms_args { int K, lanes; float after, before; };
static int mp_unit_norms(ggml_metal_op_t ctx, int idx) {
    const auto * raw = ctx->node(idx);
    if (raw->op != GGML_OP_RMS_NORM || idx + 5 >= ctx->n_nodes() || raw->ne[1] < 256 || raw->ne[2] != 1 || raw->ne[3] != 1 || raw->ne[0] % 512 || raw->ne[0]/16 > 1024 || !ctx->use_fusion() || !ggml_metal_device_get_props(ctx->dev)->has_tensor) return 0;
    const ggml_tensor * t[5];
    const ggml_op ops[5] = {GGML_OP_RMS_NORM, GGML_OP_MUL, GGML_OP_ADD, GGML_OP_RMS_NORM, GGML_OP_MUL};
    for (int i = 0; i < 5; ++i) {
        t[i] = ctx->node(idx + i);
        if (t[i]->op != ops[i] || t[i]->type != GGML_TYPE_F32 || t[i]->view_src || !ggml_is_contiguous(t[i]) || !ggml_are_same_shape(t[i], raw) || (i != 2 && i != 4 && !ctx->mp_private(idx + i, 1)) || (i == 4 && (t[i]->flags & GGML_TENSOR_FLAG_OUTPUT))) return 0;
    }
    const auto * x = t[0]->src[0], * residual = t[2]->src[0] == t[1] ? t[2]->src[1] : t[2]->src[0], * after = t[1]->src[1], * before = t[4]->src[1];
    if (t[1]->src[0] != t[0] || (t[2]->src[0] != t[1] && t[2]->src[1] != t[1]) || residual == t[1] || t[3]->src[0] != t[2] || t[4]->src[0] != t[3]) return 0;
    for (const auto * v : {x, residual}) if (v->type != GGML_TYPE_F32 || !ggml_is_contiguous(v) || !ggml_are_same_shape(v, raw)) return 0;
    for (const auto * v : {after, before}) if (v->type != GGML_TYPE_F32 || v->ne[0] != raw->ne[0] || ggml_nrows(v) != 1) return 0;
    // Products only, and all of them in this encoder.
    int uses = 0;
    for (int i = idx + 5; i < ctx->n_nodes(); ++i) for (int s = 0; s < GGML_MAX_SRC; ++s) if (const auto * src = ctx->node(i)->src[s]; src && (src == t[4] || src->view_src == t[4])) {
        const auto * reader = ctx->node(i);
        if (reader->op != GGML_OP_MUL_MAT || s != 1 || src != t[4] || !mp_tiles_fit(reader) || !mp_muse_takes(reader)) return 0;
        ++uses;
    }
    if (!uses || !ctx->mp_private(idx + 4, uses)) return 0;
    // A token's values may be written over its own inputs, but not over those of another token.
    if (!mp_apart(t[4], t[2])) return 0;
    for (const auto * v : {x, residual}) for (int i : {2, 4}) if (!mp_apart(t[i], v) && t[i]->data != v->data) { @OVER@ return 0; }
    auto pipeline = mp_late_pipeline(ctx, "kernel_mp_unit_norms");
    const int lanes = int(raw->ne[0]/16);
    if (!pipeline.pipeline || ggml_metal_pipeline_max_theads_per_threadgroup(pipeline) < lanes) return 0;
    for (int i = 0; i < 5; ++i) mp_share_settle(ctx, idx + i);
    for (int i = 0; i < 5; ++i) if (!ggml_metal_op_concurrency_check(ctx, ctx->node(idx + i))) { ggml_metal_op_concurrency_reset(ctx); break; }
    mp_norms_args args = {int(raw->ne[0]), lanes, 0, 0};
    memcpy(&args.after, t[0]->op_params, 4);
    memcpy(&args.before, t[3]->op_params, 4);
    ggml_metal_encoder_set_pipeline(ctx->enc, pipeline);
    ggml_metal_encoder_set_bytes(ctx->enc, &args, sizeof(args), 0);
    int at = 1;
    for (const auto * v : {x, after, residual, before, t[2], t[4]}) ggml_metal_encoder_set_buffer(ctx->enc, ggml_metal_get_buffer_id(v), at++);
    ggml_metal_encoder_set_threadgroup_memory_size(ctx->enc, 128, 0);
    ggml_metal_encoder_dispatch_threadgroups(ctx->enc, int(raw->ne[1]), 1, 1, lanes, 1, 1);
    for (int i = 0; i < 5; ++i) ggml_metal_op_concurrency_add(ctx, ctx->node(idx + i));      // llama.cpp does this for its own kernels only
    ctx->mp_thin.push_back(t[4]);
    return 5;
}
"""


def reader(shader, name):
    """A copy of a kernel for inputs in 16 bits, whose rows are as far apart as in 32 bits."""
    first = shader.index(f"kernel void kernel_mp_apart_{name}(")
    code = shader[first:shader.index("\n}\n", first) + 3]
    code = replace_once(code, f"kernel_mp_apart_{name}(", f"kernel_mp_apart_{name.removesuffix('_thin')}_spread(")
    if name == "inputs_all":
        code = replace_once(code, "device const float * x [[buffer(1)]]", "device const half * values [[buffer(1)]]")
        code = code.replace(") {\n", ") {\n    mp_thin_values x = {values};\n", 1)
    if name == "peaks_thin":
        return replace_once(replace_once(code, "ulong(first)*a.K", "ulong(first)*2*a.K"), "from += a.K/4", "from += a.K/2")
    return replace_once(code, "x += ulong(n)*a.K;", "x += ulong(n)*2*a.K;")


def apply(src, trace=False):
    src = dict(src)
    src[MATMUL] += KERNELS.replace("#endif\n", "".join(reader(src[MATMUL], n) for n in ("sizes_thin", "peaks_thin", "inputs_thin", "inputs_all")) + "#endif\n")
    text = src[HOST]
    mark = "    std::vector<const ggml_tensor *> mp_late;     // skipped nodes\n"
    text = replace_once(text, mark, "    std::vector<const ggml_tensor *> mp_thin;     // results in 16 bits, for products only\n" + mark)
    # The two places that prepare inputs: with other workers, and for the GPU alone.
    text = replace_once(text, "    share.thin = mp_share_all.thin == x;\n", "    share.thin = mp_share_all.thin == x;\n    share.spread = std::find(ctx->mp_thin.begin(), ctx->mp_thin.end(), x) != ctx->mp_thin.end();\n")
    text = replace_once(text, "bool small, tiles, thin = false,", "bool small, tiles, thin = false, spread = false,")
    for name in ("sizes", "peaks"):
        text = replace_once(text, f'run(ctx, thin ? "kernel_mp_apart_{name}_thin"', f'run(ctx, spread ? "kernel_mp_apart_{name}_spread" : thin ? "kernel_mp_apart_{name}_thin"')
    text = replace_once(text, 'run(ctx, all ? "kernel_mp_apart_inputs_all" : thin ?', 'run(ctx, spread ? (all ? "kernel_mp_apart_inputs_all_spread" : "kernel_mp_apart_inputs_spread") : all ? "kernel_mp_apart_inputs_all" : thin ?')
    first = text.index("static bool mp_muse_encode(")
    last = text.index("\n}\n", first) + 3
    code = text[first:last]
    code = replace_once(code, "    auto sizes = mp_late_pipeline(", "    const bool spread = std::find(ctx->mp_thin.begin(), ctx->mp_thin.end(), op->src[1]) != ctx->mp_thin.end();\n    auto sizes = mp_late_pipeline(")
    for name in ("sizes", "peaks"):
        code = replace_once(code, f'"kernel_mp_apart_{name}"', f'spread ? "kernel_mp_apart_{name}_spread" : "kernel_mp_apart_{name}"')
    code = replace_once(code, 'all ? "kernel_mp_apart_inputs_all" : "kernel_mp_apart_inputs"', 'all ? (spread ? "kernel_mp_apart_inputs_all_spread" : "kernel_mp_apart_inputs_all") : spread ? "kernel_mp_apart_inputs_spread" : "kernel_mp_apart_inputs"')
    text = text[:first] + code + text[last:]
    mark = "// Short prompts and short ends of long ones, whose GPU rows go to llama.cpp's kernel.\n"
    text = replace_once(text, mark, HOST_CODE.replace("@OVER@", 'std::fprintf(stderr, "MPNORMS over %s\\n", t[4]->name);' if trace else "") + mark)
    mark = "    if (mp_share_glu(ctx, idx)) return 1;\n"
    text = replace_once(text, mark, mark + "    if (const int nodes = mp_unit_norms(ctx, idx)) return nodes;\n")
    mark = "static int mp_share_glu(ggml_metal_op_t ctx, int idx);\n"
    src[HOST] = replace_once(text, mark, mark + "static int mp_unit_norms(ggml_metal_op_t ctx, int idx);\n")
    return src
