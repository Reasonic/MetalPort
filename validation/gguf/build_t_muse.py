"""Optional builds for Muse Glimmer 1.5 30B (dense, width 6656, all weights Q4_K).

Exact:
  museExact      exactAllRelease with one repair. That build adds a fold ADD + RMS_NORM + MUL for widths of 128 to 2048.
                 The allocator looks at operation names only, so at width 6656 it still kept the inputs of that ADD
                 alive. In the last layer the sum then moved to memory that partly covers the input of the norm before
                 it, the stock fold RMS_NORM + MUL + ADD was refused, and the last bits of the scores changed.
                 On an M2 with the 2-bit file, context 545: score bits equal stock for 3 of 3 prompts, 0 of 3 before.
  musePair       museExact, and dense Q4_K tiles are unpacked 64 columns at a time instead of 32.
                 The values are the same by construction, and on made-up blocks no output bit differed on an M5.
                 One run on an M5 with 10 cores: 10% faster with 6,656 columns, 42% slower with 19,968. The cause of the
                 second is the order of the tiles (see museWalk), so rows of more than 8,192 columns keep the usual loop.
  museWalk       museExact, and neighbouring threadgroups of dense Q4_K tiles share the tokens instead of the weight rows,
                 as this library already does for Q5_K and Q8_0. Only the order of the tiles changes, not a single sum.
  musePairWalk   both, for every width. On an M5 with 10 cores a prompt of 2,048 tokens of Muse Q4_K took 9.7 s instead of
                 15.8 to 16.3 (three runs each), and the score digests equalled stock's after prompts of 1 to 4,101 tokens.
                 build_t_muse_prompt has this path with the limits that were tested.
  musePairWalkAlone   musePairWalk, and no other operation runs beside a large Q4_K product of a prompt (512 tokens or more).
                 Stock lets the gate and the up product overlap. In one trace of a 2,048-token prompt with stock on an M5
                 the operations took 8% less GPU time one by one than together. With musePairWalk that loss was gone, so
                 this was not timed on its own. Its score digests equalled stock's.

NOT bit-exact, on top of fastTileChain, only with the matrix unit of M5. Not timed with whole prompts yet:
  museHalf       half inputs times the packed 4-bit codes, read directly from the file's blocks. Weights are not rounded.
  museByte       the same with INT8 inputs, one step per token and 256 columns.
  museWide       INT8 inputs like museByte, but the codes are unpacked to INT8 in threadgroup memory first.
  museWideWalk   museWide with the order of museWalk
One run on an M5 with 10 cores, large shapes: museHalf 13 to 20% slower than stock, museByte about the same, museWide 36 to
39% faster. INT8 inputs add an error of about 3% of the output when one input of a block is 40 times larger than the rest.
All need blocks in which the eight groups share one scale and one minimum. Every block of the published Q4_K file
is like that. A weight is then d*q - m, so out = sum over blocks of step*(d*sum(x*q) - m*sum(x)). A tensor with any other
block keeps the usual kernel.

"Audit" at the end of a name adds one MPTRACE MUSE line for each product that uses the new path.
"""
import hashlib
from pathlib import Path

from . import build_t_decode_release as release
from . import build_t_exact_prompt as prompt
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_prefill_v2 import MATMUL

FUSION = "ggml-metal-fusion.cpp"
KINDS = {"museHalf": "half", "museByte": "byte", "museWide": "wide", "museWideWalk": "wide"}
EXACT = ("museExact", "musePair", "museWalk", "musePairWalk", "musePairWalkAlone")
MODES = EXACT + tuple(KINDS) + tuple(k + "Audit" for k in KINDS)
HASHES = {**prompt.HASHES, **release.HASHES}

RAW_MATCH = "            if (ggml_metal_fusion_match_raw_pattern(gf, i, fusion.ops_all)) {"
REPAIR = """            // mp_residual_norm_check never accepts these widths, so they must not change the allocation either.
            const int64_t mp_width = gf->nodes[i]->ne[0];
            if (fusion.id == GGML_METAL_FUSION_MP_RESIDUAL && (mp_width < 128 || mp_width > 2048 || mp_width % 128)) {
                continue;
            }
"""

PAIR_HEAD = "    // Two adjacent Q5_K groups share their low-bit bytes. Unpack them together\n"
PAIR = """    // Q4_K: the same values as the general loop below, 64 columns for each multiply.
    if (is_same<T1, float>::value && is_same<block_q, block_q4_K>::value &&
            K >= 512 && K <= @LIMIT@ && M >= 128 && N >= 256) {
        static_assert(NRA == 64 && NUM_THREADS == 128, "Expected two threads per weight row");
        const int r = min(ra + int(tiitg/2), M - 1);
        const short lane = tiitg%2;
        const device block_q * row = (const device block_q *)(srcA + args.nb01*r + offset0);
        threadgroup SA * out = sa + (tiitg/2)*64 + lane*16;
        for (int k = 0; k < K; k += 64) {
            SA_4x4 tiles[2];
            dequantize_func(row + k/256, short(k/16%16 + lane), tiles[0]);
            dequantize_func(row + k/256, short(k/16%16 + 2 + lane), tiles[1]);
            threadgroup_barrier(mem_flags::mem_threadgroup);
            *(threadgroup SA_4x4 *)out = tiles[0];
            *(threadgroup SA_4x4 *)(out + 32) = tiles[1];
            threadgroup_barrier(mem_flags::mem_threadgroup);
            auto weights = tensor(sa, dextents<int, 2>(64, NRA));
            auto inputs = tensor(ptrB + k + uint64_t(rb)*strideB, dextents<int, 2>(64, N - rb), array<int, 2>({1, strideB}));
            mm.run(inputs, weights, cT);
        }
    }
    else
"""
PAIR_HOST = "                op->src[0]->type == GGML_TYPE_Q5_K && op->src[1]->type == GGML_TYPE_F32 &&\n                ggml_prec_get_src(op, 1) != GGML_PREC_F32 && ne00 >= 512"

KERNELS = r"""
@IF@
// Products with Q4_K blocks whose eight groups share one scale and one minimum: weight = d*q - m.
// Inputs are written in the order of the packed codes: byte j of a group of 64 holds columns j and j + 32.
constant int MP_MUSE_HALF = 0, MP_MUSE_BYTE = 1, MP_MUSE_WIDE = 2;
constant int MP_MUSE_ROWS = 64, MP_MUSE_TOKENS = 128;

template<typename T2, int KIND>
kernel void kernel_mp_muse_inputs(constant mp_int8_args & a [[buffer(0)]], device const float * x [[buffer(1)]],
        device T2 * out [[buffer(2)]], device float2 * steps [[buffer(3)]],
        uint n [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const int blocks = a.K/256;
    x += ulong(n)*a.K;
    out += ulong(n)*(a.K/2);
    steps += ulong(n)*blocks;
    for (int b = 0; b < blocks; ++b, x += 256, out += 128) {
        float2 v[4], top = 0, total = 0;
        FOR_UNROLL (short c = 0; c < 4; ++c) {
            v[c] = float2(x[64*c + lane], x[64*c + 32 + lane]);
            top = max(top, abs(v[c]));
        }
        float step = 1;
        if (KIND != MP_MUSE_HALF) {
            const float limit = simd_max(max(top.x, top.y));
            step = limit > 1e-30f ? limit/127 : 1;
        }
        FOR_UNROLL (short c = 0; c < 4; ++c) {
            const float2 q = KIND == MP_MUSE_HALF ? float2(half2(v[c])) : clamp(rint(v[c]/step), -127.f, 127.f);
            total += q;
            out[32*c + lane] = T2(KIND == MP_MUSE_BYTE ? q + 128 : q);
        }
        // The minimum multiplies the sum of the rounded values, so an error in x counts with the full weight only.
        const float sum = simd_sum(total.x + total.y);
        if (lane == 0) steps[b] = float2(step, sum);
    }
}

template<typename X, typename C, int KIND>
kernel void kernel_mp_muse_matmul(constant mp_int8_args & a [[buffer(0)]], device uchar * w [[buffer(1)]],
        device X * x [[buffer(2)]], device const float2 * steps [[buffer(3)]], device float * dst [[buffer(4)]],
        threadgroup float4 * rows [[threadgroup(0)]], threadgroup char4 * codes [[threadgroup(1)]],
        uint2 tg [[threadgroup_position_in_grid]], ushort t [[thread_index_in_threadgroup]]) {
    using mpp::tensor_ops::matmul2d;
    using mpp::tensor_ops::matmul2d_descriptor;
    const int ra = tg.y*MP_MUSE_ROWS, rb = tg.x*MP_MUSE_TOKENS, blocks = a.K/256, bytes = blocks*int(sizeof(block_q4_K));
    matmul2d<matmul2d_descriptor(MP_MUSE_TOKENS, MP_MUSE_ROWS, 256, false, true, true, matmul2d_descriptor::mode::multiply), execution_simdgroups<4>> mm;
    w += ulong(ra)*bytes;
    x += ulong(rb)*a.K;
    steps += ulong(rb)*blocks;
    dst += ulong(rb)*a.M + ra;
    const ushort row = t/2, lane = t%2;
    device const block_q4_K * mine = (device const block_q4_K *)(w + ulong(row)*bytes);
    float sum[128] = {};
    for (int b = 0; b < blocks; ++b) {
        device const block_q4_K & p = mine[b];
        const float d = float(p.d)*(p.scales[0] & 63), m = float(p.dmin)*(p.scales[4] & 63);
        device const uint4 * packed = (device const uint4 *)(p.qs + 64*lane);
        // out = step*(d*(product - shift) + bias*sum(x))
        float shift = 0, bias = -m;
        char4 wide[32];
        if (KIND == MP_MUSE_BYTE) {
            uint4 s = 0;
            FOR_UNROLL (short v = 0; v < 4; ++v) s += (packed[v] & 0x0f0f0f0fu) + ((packed[v] >> 4) & 0x0f0f0f0fu);
            s = (s & 0x00ff00ffu) + ((s >> 8) & 0x00ff00ffu);
            s = (s & 0xffffu) + (s >> 16);
            const uint half_row = s.x + s.y + s.z + s.w;
            shift = 128.f*float(half_row + simd_shuffle_xor(half_row, 1));
        }
        if (KIND == MP_MUSE_WIDE) {
            bias = 8*d - m;
            FOR_UNROLL (short v = 0; v < 16; ++v) {
                const uint four = packed[v/4][v%4];
                const char4 lo = char4(as_type<uchar4>(four & 0x0f0f0f0fu)) - 8, hi = char4(as_type<uchar4>((four >> 4) & 0x0f0f0f0fu)) - 8;
                wide[2*v] = char4(lo.x, hi.x, lo.y, hi.y);
                wide[2*v + 1] = char4(lo.z, hi.z, lo.w, hi.w);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (lane == 0) rows[row] = float4(d, shift, bias, 0);
        if (KIND == MP_MUSE_WIDE) FOR_UNROLL (short v = 0; v < 32; ++v) codes[row*64 + lane*32 + v] = wide[v];
        threadgroup_barrier(mem_flags::mem_threadgroup);

        auto inputs = tensor(x + b*256, dextents<int, 2>(256, a.N - rb), array<int, 2>({1, a.K}));
        auto weights = @WEIGHTS@;
        auto c = mm.template get_destination_cooperative_tensor<decltype(inputs), decltype(weights), C>();
        mm.run(inputs, weights, c);
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < c.get_capacity(); ++i) {
            if (i >= 128 || !c.is_valid_element(i)) continue;
            auto at = c.get_multidimensional_index(i);
            const int n = at[1];
            if (rb + n >= a.N) continue;
            const float4 r = rows[at[0]];
            const float2 s = steps[n*blocks + b];
            sum[i] += s.x*(r.x*(float(c[i]) - r.y) + r.z*s.y);
            if (b == blocks - 1) dst[ulong(n)*a.M + at[0]] = sum[i];
        }
    }
}
@INSTANCES@
#endif
"""
TYPES = {"half": ("half2", "half", "float", "MP_MUSE_HALF"), "byte": ("uchar2", "uchar", "int", "MP_MUSE_BYTE"),
         "wide": ("char2", "int8_t", "int", "MP_MUSE_WIDE")}

IF = "#ifdef GGML_METAL_HAS_TENSOR"
# Older versions of macOS 26 have no 4-bit tensors. There the kernel is absent and the host keeps the usual path.
IF_PACKED = "#if defined(GGML_METAL_HAS_TENSOR) && defined(__HAVE_INT4B_FORMAT_TYPE__)"
CODES = "tensor((threadgroup int8_t *) codes, dextents<int, 2>(256, MP_MUSE_ROWS))"
PACKED = """tensor<device uint4b_format, dextents<int, 2>, tensor_inline>(w + ulong(b)*sizeof(block_q4_K) + 16,
            dextents<int, 2>(256, MP_MUSE_ROWS), array<int, 2>({1, 2*bytes}))"""

HOST_CODE = r"""
// Rounded inputs and their steps, kept behind the output.
struct mp_muse_plan { size_t inputs, steps, total; };
static bool mp_muse_plan_for(const ggml_tensor * op, mp_muse_plan & plan) {
    const auto * w = op->src[0], * x = op->src[1];
    if (op->op != GGML_OP_MUL_MAT || !w || !x || w->type != GGML_TYPE_Q4_K || x->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 ||
        !ggml_is_matrix(w) || !ggml_is_matrix(x) || !ggml_is_matrix(op) || !ggml_is_contiguous(w) || !ggml_is_contiguous(x) ||
        !ggml_is_contiguous(op) || op->view_src || ggml_prec_get_src(op, 1) == GGML_PREC_F32 || ggml_get_src_scale(op, 0) ||
        w->ne[0] < 1024 || w->ne[0] > 65536 || w->ne[0] % 256 || w->ne[1] < 256 || w->ne[1] % 64 || x->ne[1] < 128 || x->ne[1] > 65536) return false;
    plan.inputs = GGML_PAD(ggml_nbytes(op), 256);
    plan.steps = plan.inputs + GGML_PAD(size_t(ggml_nelements(x))*@SIZE@, 256);
    plan.total = plan.steps + size_t(ggml_nelements(x))/256*2*sizeof(float);
    return true;
}
static size_t mp_muse_extra(const ggml_tensor * op) {
    mp_muse_plan plan;
    return mp_muse_plan_for(op, plan) ? plan.total - ggml_nbytes(op) : 0;
}
static bool mp_muse_even(const uint8_t * block) {
    const uint8_t * s = block + 4;      // d, dmin, scales[12], qs[128]
    bool even = true;
    for (int j = 0; j < 4; ++j) {
        even &= (s[j] & 63) == (s[0] & 63) && (s[4 + j] & 63) == (s[4] & 63);
        even &= ((s[8 + j] & 15) | (s[j] >> 6 << 4)) == (s[0] & 63) && ((s[8 + j] >> 4) | (s[4 + j] >> 6 << 4)) == (s[4] & 63);
    }
    return even;
}
// Reads the header of every block once for each tensor. A few headers are hashed on every call, so that another model
// loaded at the same address is checked again.
static bool mp_muse_uniform(const ggml_tensor * w) {
    if (w->op != GGML_OP_NONE || w->view_src || !w->buffer || ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
        !ggml_metal_buffer_is_shared((ggml_metal_buffer_t) w->buffer->context)) return false;
    const auto * data = (const uint8_t *) w->data;
    const size_t bytes = 144, blocks = ggml_nbytes(w)/bytes;
    if (ggml_type_size(GGML_TYPE_Q4_K) != bytes) return false;
    uint64_t mark = blocks;
    for (size_t i = 0; i < 64; ++i) {
        uint64_t head[2];
        std::memcpy(head, data + blocks*i/64*bytes, sizeof(head));
        mark = (mark ^ head[0])*0x9e3779b97f4a7c15ull;
        mark = (mark ^ (mark >> 32) ^ head[1])*0x9e3779b97f4a7c15ull;
    }
    struct seen { uint64_t mark; bool even; };
    static std::mutex mutex;
    static std::map<const void *, seen> known;
    std::lock_guard<std::mutex> lock(mutex);
    const auto it = known.find(data);
    if (it != known.end() && it->second.mark == mark) return it->second.even;
    std::atomic<bool> even{true};
    std::atomic<size_t> next{0};
    std::vector<std::thread> team;
    const size_t part = 1 << 16;
    for (int t = 0; t < 8; ++t) team.emplace_back([&] {
        for (size_t from; even && (from = next.fetch_add(part)) < blocks;)
            for (size_t i = from; i < std::min(blocks, from + part); ++i)
                if (!mp_muse_even(data + i*bytes)) { even = false; return; }
    });
    for (auto & t : team) t.join();
    known[data] = {mark, even};
    return even;
}
static bool mp_muse_encode(ggml_metal_op_t ctx, const ggml_tensor * op) {
    const auto * props = ggml_metal_device_get_props(ctx->dev);
    mp_muse_plan plan;
    if (!props->has_tensor || props->max_theadgroup_memory_size < 32768 || !mp_muse_plan_for(op, plan) || !mp_muse_uniform(op->src[0])) return false;
    auto inputs = mp_late_pipeline(ctx, "kernel_mp_muse_inputs_@KIND@"), matmul = mp_late_pipeline(ctx, "kernel_mp_muse_matmul_@KIND@");
    if (!inputs.pipeline || !matmul.pipeline || ggml_metal_pipeline_max_theads_per_threadgroup(matmul) < 128) return false;
    int dims[4] = {int(op->src[0]->ne[0]), int(op->ne[0]), int(op->ne[1]), 0};
    const auto dst = ggml_metal_get_buffer_id(op);
    auto at = [&](size_t offset) { auto b = dst; b.offs += offset; return b; };
    auto enc = ctx->enc;
    ggml_metal_encoder_set_pipeline(enc, inputs);
    ggml_metal_encoder_set_bytes(enc, dims, sizeof(dims), 0);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[1]), 1);
    ggml_metal_encoder_set_buffer(enc, at(plan.inputs), 2);
    ggml_metal_encoder_set_buffer(enc, at(plan.steps), 3);
    ggml_metal_encoder_dispatch_threadgroups(enc, dims[2], 1, 1, 32, 1, 1);
    ggml_metal_op_concurrency_reset(ctx);
    ggml_metal_encoder_set_pipeline(enc, matmul);
    ggml_metal_encoder_set_bytes(enc, dims, sizeof(dims), 0);
    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[0]), 1);
    ggml_metal_encoder_set_buffer(enc, at(plan.inputs), 2);
    ggml_metal_encoder_set_buffer(enc, at(plan.steps), 3);
    ggml_metal_encoder_set_buffer(enc, dst, 4);
    ggml_metal_encoder_set_threadgroup_memory_size(enc, 1024, 0);
    ggml_metal_encoder_set_threadgroup_memory_size(enc, @CODES@, 1);
    ggml_metal_encoder_dispatch_threadgroups(enc, (dims[2] + 127)/128, dims[1]/64, 1, 128, 1, 1);
    @TRACE@
    return true;
}
"""
EXTRA_HEAD = "size_t ggml_metal_op_mp_int8_extra(const ggml_tensor * op) {\n"
EXTRA_BODY = "    return mp_int8_plan_for(op, plan) ? plan.total - ggml_nbytes(op) : 0;\n"
CALL = "    if (mp_int8_encode(ctx, op)) return 1;\n"


def repair(src):
    """Allocation as in stock for rows the residual fold can never take."""
    src[FUSION] = replace_once(src[FUSION], RAW_MATCH, REPAIR + RAW_MATCH)
    return src


def pair(src, limit=8192):
    src[MATMUL] = replace_once(src[MATMUL], PAIR_HEAD, PAIR.replace("@LIMIT@", str(limit)) + PAIR_HEAD)
    src[HOST] = replace_once(src[HOST], PAIR_HOST, PAIR_HOST.replace("op->src[0]->type == GGML_TYPE_Q5_K",
                             f"(op->src[0]->type == GGML_TYPE_Q5_K || (op->src[0]->type == GGML_TYPE_Q4_K && ne00 <= {limit}))"))
    return src


WALK = "(is_same<block_q, block_q5_K>::value || is_same<block_q, block_q8_0>::value)\n            && K >= 1024 && M >= 512 && N >= 512) {"
WIDE_WALK = "const int ra = tg.y*MP_MUSE_ROWS, rb = tg.x*MP_MUSE_TOKENS, blocks"
WIDE_WALKED = """// Neighbouring threadgroups share the tokens, so they read the same inputs at about the same time.
    const uint across = (uint(a.N) + MP_MUSE_TOKENS - 1)/MP_MUSE_TOKENS, down = uint(a.M)/MP_MUSE_ROWS, slot = tg.y*across + tg.x;
    const int ra = slot%down*MP_MUSE_ROWS, rb = slot/down*MP_MUSE_TOKENS, blocks"""


def walk(src):
    """The order of tiles that the Q5_K and Q8_0 products already have, for Q4_K."""
    src[MATMUL] = replace_once(src[MATMUL], WALK, WALK.replace("(is_same<block_q, block_q5_K>", "(is_same<block_q, block_q4_K>::value || is_same<block_q, block_q5_K>"))
    return src


ALONE_FROM = "        if (mp_route_encode(ctx, op)) return 1;\n        auto pipeline = ggml_metal_library_get_pipeline_mul_mm(lib, op);\n"
ALONE_TO = "        ggml_metal_encoder_dispatch_threadgroups(enc, ((ne11 + nr1 - 1) / nr1), ((ne01 + nr0 - 1) / nr0), ne12 * ne13, 32, nsg, 1);\n    } else {\n        return ggml_metal_op_mul_mat_mv(ctx, idx);\n"


def alone(src):
    """Barriers around large prompt products. They change when an operation runs, not what it computes."""
    host = replace_once(src[HOST], ALONE_FROM, ALONE_FROM + """        const bool mp_alone = props_dev->has_tensor && op->src[0]->type == GGML_TYPE_Q4_K && op->src[1]->type == GGML_TYPE_F32 &&
                ne00 >= 1024 && ne01 >= 512 && ne11 >= 512;
        if (mp_alone) ggml_metal_op_concurrency_reset(ctx);
""")
    src[HOST] = replace_once(host, ALONE_TO, ALONE_TO.replace("    } else {", "        if (mp_alone) ggml_metal_op_concurrency_reset(ctx);\n    } else {"))
    return src


def walk_wide(src):
    src[MATMUL] = replace_once(src[MATMUL], WIDE_WALK, WIDE_WALKED)
    return src


def dense(src, kind, audit=False):
    two, one, out, const = TYPES[kind]
    names = (f"typedef decltype(kernel_mp_muse_inputs<{two}, {const}>) mp_muse_inputs_t;\n"
             f'template [[host_name("kernel_mp_muse_inputs_{kind}")]] kernel mp_muse_inputs_t kernel_mp_muse_inputs<{two}, {const}>;\n'
             f"typedef decltype(kernel_mp_muse_matmul<{one}, {out}, {const}>) mp_muse_matmul_t;\n"
             f'template [[host_name("kernel_mp_muse_matmul_{kind}")]] kernel mp_muse_matmul_t kernel_mp_muse_matmul<{one}, {out}, {const}>;')
    src[MATMUL] += (KERNELS.replace("@INSTANCES@", names).replace("@IF@", IF if kind == "wide" else IF_PACKED)
                    .replace("@WEIGHTS@", CODES if kind == "wide" else PACKED))
    trace = r'std::fprintf(stderr, "MPTRACE MUSE %d %d %d\n", dims[0], dims[1], dims[2]);' if audit else ""
    code = HOST_CODE.replace("@SIZE@", "2" if kind == "half" else "1").replace("@KIND@", kind).replace("@CODES@", "16384" if kind == "wide" else "16").replace("@TRACE@", trace)
    host = replace_once(src[HOST], EXTRA_HEAD, code + EXTRA_HEAD)
    host = replace_once(host, EXTRA_BODY, EXTRA_BODY.replace(" : 0;", " : mp_muse_extra(op);"))
    host = replace_once(host, CALL, "    if (mp_muse_encode(ctx, op)) return 1;\n" + CALL)
    src[HOST] = "#include <atomic>\n#include <map>\n#include <mutex>\n#include <thread>\n#include <vector>\n" + host
    return src


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    if mode in EXACT:
        src = repair(prompt.patch_sources(raw, "exactAllRelease"))
        # In the usual order the wide pair loop is slow for long rows. The other order removes that.
        src = pair(src, 1 << 30 if "Walk" in mode else 8192) if "Pair" in mode else src
        src = walk(src) if "Walk" in mode else src
        return alone(src) if mode.endswith("Alone") else src
    src = dense(repair(release.patch_sources(raw, "fastTileChain")), KINDS[mode.removesuffix("Audit")], mode.endswith("Audit"))
    return walk_wide(src) if "Walk" in mode else src


def place(rental, mode):
    """Library and worker in one folder, under a name of its own."""
    lib = rental.root / f"build-{mode}-{hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:8]}-library"
    dest = lib.with_name(lib.name.replace("-library", "-own"))
    if not dest.exists():
        if not lib.exists():
            rental.stage(Path(__file__).stem.removeprefix("build_"), mode).rename(lib)
        release.build_worker(rental.root / "src", lib, dest)
    return dest


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
