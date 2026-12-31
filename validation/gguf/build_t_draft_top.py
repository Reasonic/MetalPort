"""draftTop: the few best of a long row, as the draft's selector needs them. The same tokens as llama.cpp picks, in fewer readings of the row.

llama.cpp finds the 16 best of about 250,000 scores in six readings, four of them with a shared counter for every score. Here two are enough. Each SIMD
group finds the best score of its own part of the row. With 32 parts, the 16th best of these is a floor: at least 16 scores reach it, and usually
few more do. The second reading collects those that do, and they are ranked among themselves. If too many pass, the floor is raised with
what was collected, and the row is read once more. Between equal scores the lower token wins, as in llama.cpp. MP_DRAFT_TOP=0 turns it off.
"""
from .build_moe import replace_once
from .build_prefill import HOST
from .build_prefill_v2 import MATMUL

MOST = 16       # best values: no more than SIMD groups, which hold 32 threads each
ROOM = 512      # collected values, and the fewest threads
KERNEL = r"""
struct mp_top_args { int columns, few; ulong step; };
static inline uint mp_top_key(float x) { const uint y = as_type<uint>(x); return y & 0x80000000u ? ~y : y | 0x80000000u; }      // rising with the score
static inline bool mp_top_before(uint2 a, uint2 b) { return a.x > b.x || (a.x == b.x && a.y < b.y); }
kernel void kernel_mp_draft_top(constant mp_top_args & a [[buffer(0)]], device const char * src [[buffer(1)]], device int * dst [[buffer(2)]],
        uint row [[threadgroup_position_in_grid]], uint me [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]], uint width [[threads_per_simdgroup]],
        uint part [[simdgroup_index_in_threadgroup]], uint parts [[simdgroups_per_threadgroup]]) {
    threadgroup uint2 found[ROOM], best[64], floor;
    threadgroup atomic_uint count;
    device const float * x = (device const float *) (src + a.step*row);
    const uint few = a.few, size = (a.columns + parts - 1)/parts, from = part*size, to = min(from + size, uint(a.columns));
    uint2 mine = uint2(0, UINT_MAX);
    for (uint i = from + lane; i < to; i += width) { const uint2 v = uint2(mp_top_key(x[i]), i); if (mp_top_before(v, mine)) mine = v; }
    const uint top = simd_max(mine.x), at = simd_min(mine.x == top ? mine.y : UINT_MAX);
    if (lane == 0) best[part] = uint2(top, at);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (me < parts) {
        uint rank = 0;
        for (uint j = 0; j < parts; ++j) rank += mp_top_before(best[j], best[me]);
        if (rank == few - 1) floor = best[me];
    }
    uint n = 0;
    while (true) {
        if (me == 0) atomic_store_explicit(&count, 0, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const uint2 low = floor;
        for (uint i = from + lane; i < to; i += width) {
            const uint2 v = uint2(mp_top_key(x[i]), i);
            if (mp_top_before(low, v)) continue;
            const uint slot = atomic_fetch_add_explicit(&count, 1, memory_order_relaxed);
            if (slot < ROOM) found[slot] = v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        n = atomic_load_explicit(&count, memory_order_relaxed);
        const bool full = n > ROOM;
        n = min(n, uint(ROOM));
        uint rank = 0;
        if (me < n) for (uint j = 0; j < n; ++j) rank += mp_top_before(found[j], found[me]);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (me < n && !full && rank < few) dst[row*few + rank] = int(found[me].y);
        if (!full) return;
        if (me < n && rank == few - 1) floor = found[me];
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
""".replace("ROOM", str(ROOM))
CODE = r"""static bool mp_draft_top(ggml_metal_op_t ctx, int idx) {
    static const char * off = std::getenv("MP_DRAFT_TOP");
    const auto * op = ctx->node(idx), * x = op->src[0];
    if ((off && !std::strcmp(off, "0")) || op->ne[0] > MOST || x->ne[0] < 16384 || x->ne[2] != 1 || x->ne[3] != 1 || x->type != GGML_TYPE_F32 || !ggml_is_contiguous(x)) return false;
    auto pipeline = mp_late_pipeline(ctx, "kernel_mp_draft_top");
    const int threads = std::min(1024, ggml_metal_pipeline_max_theads_per_threadgroup(pipeline));
    if (threads < ROOM) return false;
    struct { int columns, few; uint64_t step; } args = {int(x->ne[0]), int(op->ne[0]), x->nb[1]};
    ggml_metal_encoder_set_pipeline(ctx->enc, pipeline);
    ggml_metal_encoder_set_bytes(ctx->enc, &args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer(ctx->enc, ggml_metal_get_buffer_id(x), 1);
    ggml_metal_encoder_set_buffer(ctx->enc, ggml_metal_get_buffer_id(op), 2);
    ggml_metal_encoder_dispatch_threadgroups(ctx->enc, x->ne[1], 1, 1, threads, 1, 1);
    return true;
}

""".replace("MOST", str(MOST)).replace("ROOM", str(ROOM))


def apply(src):
    """Part of build_t_draft_conv, which the fast mode with --pieces has."""
    mark = "int ggml_metal_op_top_k(ggml_metal_op_t ctx, int idx) {\n"
    return {**src, MATMUL: src[MATMUL] + KERNEL, HOST: replace_once(src[HOST], mark, CODE + mark + "    if (mp_draft_top(ctx, idx)) return 1;\n")}
