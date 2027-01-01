"""draftCopy: a DFlash2 draft on the matrix unit of M5 reads half of the output matrix. Changes the last bits of the draft's scores, so other guesses are possible, never another answer.

A draft uses the target's output matrix, but its selector only looks at the 16 best words of each position. A copy with the upper 2 of the 4 bits
of each weight, without calibration, finds the few hundred words that can be among them. Their scores are then calculated with all 4 bits, like today.
In recorded drafts of 8 texts in 5 languages the best word was always among the first 256 of the copy. A word that is lost
only costs a guess: the target checks every token with the whole matrix.

The scores of the other words stay the rough ones of the copy. They lie below the floor of the search, so they do not get among the best.
The copy is made on the GPU at the first draft and takes 68 bytes for 256 weights, 357 MB for Muse.

A failed trial, in no build. MacBook M5, 31 December 2026: the product alone took 3.8 instead of 5.0 ms, search and exact scores included. In the engine nothing of
that was left: 21.5 instead of 21.4 ms for a draft, the same tokens per step and answers, and 0.7 to 6.5% fewer tokens/s for four texts, two rounds in turns.
MP_DRAFT_COPY=256 turned it on, the number of words kept.
"""
from . import build_t_muse_apart as apart
from .build_moe import replace_once
from .build_prefill import HOST
from .build_prefill_v2 import MATMUL
from .build_t_m2_prompt import CONTEXT

WORDS, ROOM = 256, 512          # words to keep for a position, and places for them
# A tile of the copy: 32 rows and 256 columns with 4 times 16 bytes for each row, then the 32 pairs of scale and minimum.
# Two bytes hold four columns j and the four at j + 32: byte 0 columns 0 and 1, byte 1 columns 2 and 3.
KERNELS = r"""
struct mp_small_args { int K, M, N, words; };
static inline uint mp_small_pack(uint four) { const uint a = four >> 2 & 0x33333333, b = a | a >> 6; return (b & 0xff) | (b >> 8 & 0xff00); }
kernel void kernel_mp_small_copy(constant mp_small_args & a [[buffer(0)]], device const uint * from [[buffer(1)]], device ushort * to [[buffer(2)]], uint tile [[threadgroup_position_in_grid]],
        uint i [[thread_index_in_threadgroup]]) {
    from += tile*(4224/4); to += tile*(2176/2);
    for (uint j = i; j < 1024; j += 256) to[j] = ushort(mp_small_pack(from[j]));
    if (i < 32) ((device uint *) to)[512 + i] = from[1024 + i];
}
static inline uint mp_small_key(float x) { const uint y = as_type<uint>(x); return y & 0x80000000u ? ~y : y | 0x80000000u; }      // rises with the score
// The words that reach a floor. Each of the threads finds the best of its own words. The floor is the score that `words` of these reach, so at least as
// many words do, and hardly more: about 295 for 256 and 1,024 threads. The best word of a thread is stored first, so none of the first ones is lost.
kernel void kernel_mp_small_pick(constant mp_small_args & a [[buffer(0)]], device const float * scores [[buffer(1)]], device uint * list [[buffer(2)]],
        uint row [[threadgroup_position_in_grid]], uint me [[thread_index_in_threadgroup]], uint threads [[threads_per_threadgroup]]) {
    threadgroup float best[1024];
    threadgroup atomic_uint count, floor;
    scores += ulong(row)*a.M; list += row*ROOM;
    float top = -INFINITY;
    uint at = me;
    for (uint m = me; m < uint(a.M); m += threads) if (scores[m] > top) { top = scores[m]; at = m; }
    best[me] = top;
    if (me == 0) { atomic_store_explicit(&count, 0, memory_order_relaxed); atomic_store_explicit(&floor, 0, memory_order_relaxed); }
    for (uint i = me; i < ROOM; i += threads) list[i] = UINT_MAX;
    threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
    uint reach = 0;
    for (uint i = 0; i < threads; ++i) reach += best[i] >= top;
    if (reach >= uint(a.words)) atomic_fetch_max_explicit(&floor, mp_small_key(top), memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint low = atomic_load_explicit(&floor, memory_order_relaxed);
    const bool mine = mp_small_key(top) >= low;
    if (mine) { const uint slot = atomic_fetch_add_explicit(&count, 1, memory_order_relaxed); if (slot < ROOM) list[slot] = at; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (mine) for (uint m = me; m < uint(a.M); m += threads) if (m != at && mp_small_key(scores[m]) >= low) {
        const uint slot = atomic_fetch_add_explicit(&count, 1, memory_order_relaxed);
        if (slot < ROOM) list[slot] = m;
    }
}
// The scores of these words with all 4 bits, a SIMD group for each. Weights in the tiles of build_t_unit_rows.
kernel void kernel_mp_small_exact(constant mp_small_args & a [[buffer(0)]], device const uchar * w [[buffer(1)]], device const half * x [[buffer(2)]], device float * scores [[buffer(3)]],
        device const float * steps [[buffer(4)]], device const uint * list [[buffer(5)]], uint2 tg [[threadgroup_position_in_grid]], uint sg [[simdgroup_index_in_threadgroup]],
        uint lane [[thread_index_in_simdgroup]]) {
    const uint n = tg.y, m = list[n*ROOM + tg.x*8 + sg], slot = m%32;
    if (m == UINT_MAX) return;
    w += ulong(m/32)*(a.K/256*4224); x += ulong(n)*a.K;
    float sum = 0;
    for (int b = 0; b < a.K/256; ++b) {
        const float2 s = float2(((device const half2 *) (w + 4096))[slot]);
        FOR_UNROLL (int g = 0; g < 4; ++g) {
            const uint q = w[g*1024 + slot*32 + lane];
            sum += float(x[64*g + lane])*(s.x*(q & 15) - s.y) + float(x[64*g + 32 + lane])*(s.x*(q >> 4) - s.y);
        }
        w += 4224; x += 256;
    }
    sum = simd_sum(sum)*steps[n];
    if (lane == 0) scores[ulong(n)*a.M + m] = sum;
}
""".replace("ROOM", str(ROOM))
CODE = r"""// A draft's product with the output matrix, if only a search for the best words reads it. 0: none.
static int mp_small_wanted(ggml_metal_op_t ctx, const ggml_tensor * op, int idx) {
    static const char * set = std::getenv("MP_DRAFT_COPY");
    const int words = set ? std::atoi(set) : 0;
    if (words < 32 || words > ROOM - 64 || op->src[0]->ne[1] < 65536 || op->src[1]->ne[1] > 16) return 0;
    for (int i = idx + 1; i < std::min(ctx->n_nodes(), idx + 16); ++i) {
        const auto * t = ctx->node(i);
        if (t->op != GGML_OP_TOP_K) continue;
        if (t->ne[0] > 32) return 0;
        // Between the two only what keeps the order of the scores.
        for (t = t->src[0]; t && t != op; t = t->src[0]) {
            const bool rises = (t->op == GGML_OP_SCALE && ggml_get_op_params_f32(t, 0) > 0) || (t->op == GGML_OP_UNARY && ggml_get_unary_op(t) == GGML_UNARY_OP_TANH);
            if (!rises && t->op != GGML_OP_VIEW && t->op != GGML_OP_CONT && t->op != GGML_OP_RESHAPE) return 0;
        }
        return t ? words : 0;
    }
    return 0;
}
// The place of the copy, made here if it is not there yet, and the lists of words behind it.
static bool mp_small_copy(ggml_metal_op_t ctx, const ggml_tensor * w, ggml_metal_buffer_id & copy, ggml_metal_buffer_id & list) {
    static const void * key = nullptr;
    static uint64_t seen = 0;
    const size_t tiles = size_t(w->ne[0]/256*(w->ne[1]/32)), bytes = GGML_PAD(tiles*2176, 256);
    copy = list = {ggml_mp_small_scratch(ggml_metal_device_get_obj(ctx->dev), bytes + 16*ROOM*4), 0};
    list.offs = bytes;
    if (!copy.metal) return false;
    if (key == w->data && seen == mp_buffers_freed()) return true;
    key = w->data; seen = mp_buffers_freed();
    int args[4] = {int(w->ne[0]), int(w->ne[1]), 0, 0};
    ggml_metal_encoder_set_pipeline(ctx->enc, mp_late_pipeline(ctx, "kernel_mp_small_copy"));
    ggml_metal_encoder_set_bytes(ctx->enc, args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer(ctx->enc, mp_compact_place(w), 1);
    ggml_metal_encoder_set_buffer(ctx->enc, copy, 2);
    ggml_metal_encoder_dispatch_threadgroups(ctx->enc, int(tiles), 1, 1, 256, 1, 1);
    ggml_metal_op_concurrency_reset(ctx);
    return true;
}
static void mp_small_run(ggml_metal_op_t ctx, const ggml_tensor * op, int words, ggml_metal_buffer_id half, ggml_metal_buffer_id steps, ggml_metal_buffer_id list) {
    const auto * w = op->src[0];
    const int N = int(op->ne[1]);
    int args[4] = {int(w->ne[0]), int(w->ne[1]), N, words};
    auto enc = ctx->enc;
    auto pick = mp_late_pipeline(ctx, "kernel_mp_small_pick");
    ggml_metal_op_concurrency_reset(ctx);
    ggml_metal_encoder_set_pipeline(enc, pick);
    ggml_metal_encoder_set_bytes(enc, args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op), 1);
    ggml_metal_encoder_set_buffer(enc, list, 2);
    ggml_metal_encoder_dispatch_threadgroups(enc, N, 1, 1, std::min(1024, ggml_metal_pipeline_max_theads_per_threadgroup(pick)), 1, 1);
    ggml_metal_op_concurrency_reset(ctx);
    ggml_metal_encoder_set_pipeline(enc, mp_late_pipeline(ctx, "kernel_mp_small_exact"));
    ggml_metal_encoder_set_bytes(enc, args, sizeof(args), 0);
    ggml_metal_encoder_set_buffer(enc, mp_compact_place(w), 1);
    ggml_metal_encoder_set_buffer(enc, half, 2);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op), 3);
    ggml_metal_encoder_set_buffer(enc, steps, 4);
    ggml_metal_encoder_set_buffer(enc, list, 5);
    ggml_metal_encoder_dispatch_threadgroups(enc, ROOM/8, N, 1, 32, 8, 1);
    ggml_metal_op_concurrency_reset(ctx);
}
""".replace("ROOM", str(ROOM))


def shader(text):
    """The product of build_t_unit_rows for tiles of the copy. A code stands for the middle of the four that share its upper bits."""
    text = replace_once(text, "        w += ulong(row)*(K/256*(LAYOUT ? 132 : 144));\n", "        if (LAYOUT == 3) { codes = w + ulong(row/32)*(K/256*2176); slot = row%32; return; }\n        w += ulong(row)*(K/256*(LAYOUT ? 132 : 144));\n")
    text = replace_once(text, "    uint four(int g, ushort j) const {\n", "    uint four(int g, ushort j) const {\n        if (LAYOUT == 3) { const uint two = *(device const ushort *)(codes + g/4*2176 + g%4*512 + slot*16 + j/2); return (two & 0xff) | (two & 0xff00) << 8; }\n")
    text = replace_once(text, "    float2 scale(int g) const {\n", "    float2 scale(int g) const {\n        if (LAYOUT == 3) { const float2 s = float2(((device const half2 *)(codes + g/4*2176 + 2048))[slot]); return float2(s.x, s.y - 1.5f*s.x); }\n")
    text = replace_once(text, "                const half2 p = as_type<half2>((low & 0x03c003c0u) | 0x48004800u), q = as_type<half2>((high & 0x03c003c0u) | 0x48004800u);\n",
                        "                const uint twos = h ? four[i] << 4 : four[i] << 8;\n"
                        "                const half2 p = as_type<half2>((LAYOUT == 3 ? twos & 0x03000300u : low & 0x03c003c0u) | 0x48004800u), q = as_type<half2>((LAYOUT == 3 ? twos >> 2 & 0x03000300u : high & 0x03c003c0u) | 0x48004800u);\n")
    first, _, rest = text.rpartition('template [[host_name("kernel_mp_unit_rows_')
    line, end, more = rest.partition("\n")
    name = 'template [[host_name("kernel_mp_unit_rows_small")]] kernel decltype(kernel_mp_unit_rows<8, 3, 1, true, half>) kernel_mp_unit_rows<8, 3, 1, true, half>;'
    return first + 'template [[host_name("kernel_mp_unit_rows_' + line + "\n" + name + "\n" + more


def apply(src):
    """After build_t_unit_share."""
    src = {**src, MATMUL: shader(src[MATMUL]) + KERNELS}
    text = src[HOST]
    mark = "static bool mp_unit_encode(ggml_metal_op_t ctx, const ggml_tensor * op, int idx) {\n"
    text = replace_once(text, mark, CODE + mark)
    old = "    for (int first = 0; first < x->ne[1]; first += 16) {\n        args[2] = std::min(16, int(x->ne[1]) - first);\n        ggml_metal_encoder_set_pipeline(enc, rows);\n"
    text = replace_once(text, old, "    ggml_metal_buffer_id copy, list;\n    int words = small ? mp_small_wanted(ctx, op, idx) : 0;\n    if (words && !mp_small_copy(ctx, w, copy, list)) words = 0;\n"
                        '    if (words) rows = mp_late_pipeline(ctx, "kernel_mp_unit_rows_small");\n' + old)
    old = "        ggml_metal_encoder_set_buffer(enc, small ? mp_compact_place(w) : ggml_metal_get_buffer_id(w), 1);\n        ggml_metal_encoder_set_buffer(enc, at(ready.half, size_t(2*w->ne[0]*first)), 2);\n"
    text = replace_once(text, old, old.replace("small ? mp", "words ? copy : small ? mp"))
    old = "        ggml_metal_encoder_dispatch_threadgroups(enc, args[1]/32, 1, 1, 32, 8, 1);\n    }\n"
    text = replace_once(text, old, old + "    if (words) mp_small_run(ctx, op, words, ready.half, ready.steps, list);\n")
    src[HOST] = replace_once(text, "\nstruct ggml_metal_op {", '\nextern "C" void * ggml_mp_small_scratch(void * device, size_t bytes);\nstruct ggml_metal_op {')
    own = src[CONTEXT][src[CONTEXT].index(apart.SCRATCH):]
    own = own[:own.index("\n}\n") + 3]
    src[CONTEXT] = replace_once(src[CONTEXT], own, own + own.replace("ggml_mp_scratch", "ggml_mp_small_scratch"))
    return src
