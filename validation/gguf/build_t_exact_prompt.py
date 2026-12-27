"""Exact prompt changes on top of the frozen exact build. Same rounded operations per output, other ways to move the data.

attention: sparse prompt attention, eight heads per key head. The reference hands every weight to all lanes with a SIMD
shuffle, one head at a time. A shuffle costs about as much as eight products on the M5 Max (run 133822), so it took a
quarter of the blend. Here the 32 x 8 scores and weights of a SIMD group go through 1 KB of threadgroup memory, where one
load brings four heads. simd_sum adds lanes as a binary tree, neighbours first, each level rounded to FP32 (run 133822).
quad_sum gives the first two levels, so each lane of a quad then takes another key and three exchanges finish four sums at
once. Every addition has the same two operands as before. Running maximum, rescaling, chains and merge are unchanged.

delta: gated delta net for 1,024 tokens or more. Eight rows per SIMD group, four sums finished at once in the same way, and
the next token's inputs loaded one step ahead. Replay, the fused state write and views with odd offsets work as before.

index: scores of the sparse index with up to four heads. The reference multiplies 8 x 8 tiles of eight heads, so with four
heads half of every product is zeros. Here a tile holds two tokens, and all queries of a threadgroup are staged at once.

Modes: <name> and <name>Chain stack on the frozen first builds, <name>Release on freeze A's finalExactChain (with place(),
library and worker). <name>Audit prints a line per use.
"""
import hashlib
from pathlib import Path

from . import build_t_decode_final as final
from . import build_t_decode_release as release
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_prefill_v2 import MATMUL

PARTS = {"exactAttention": ("attention",), "exactDelta": ("delta",), "exactPrompt": ("attention", "delta"), "exactAll": ("attention", "delta", "index")}
MODES = tuple(PARTS) + tuple(m + a for m in PARTS for a in ("Chain", "Release", "Audit"))
HASHES = {**final.HASHES, **release.HASHES}

FINISH = r"""
// Levels three to five of simd_sum. x holds the sum of the lane's own quad.
inline float mp_exact_finish(float x) {
#pragma METAL fp math_mode(safe)
    x = x + simd_shuffle_xor(x, ushort(4));
    x = x + simd_shuffle_xor(x, ushort(8));
    return x + simd_shuffle_xor(x, ushort(16));
}
// Lane j of every quad takes sum j.
inline float mp_exact_take(float4 part, ushort j) {
    return select(select(part.x, part.y, j == 1), select(part.z, part.w, j == 3), j >= 2);
}
"""
ATTENTION = r"""
// Exact sparse attention: one token, the eight heads of one key head, four SIMD groups with every fourth block of 32 keys.
kernel void kernel_mp_exact_attention(constant ggml_metal_kargs_flash_attn_ext_vec & args [[buffer(0)]],
        device const char * q [[buffer(1)]], device const char * k [[buffer(2)]], device const char * v [[buffer(3)]],
        device float4 * dst [[buffer(7)]], device const int * idx [[buffer(8)]], threadgroup float * shared [[threadgroup(0)]],
        uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr short Q = 8, NSG = 4, SLICE = 4, ROOM = NSG/2*SLICE;
    const int head0 = (tg.x/8)*Q, token = tg.y*8 + tg.x%8, stream = tg.z;
    if (token >= args.ne01) return;
    q += ulong(token)*args.nb01 + ulong(head0)*args.nb02 + ulong(stream)*args.nb03;
    const int kh = head0/(args.ne02/args.ne_12_2), ks = stream/(args.ne03/args.ne_12_3);
    k += ulong(kh)*args.nb12 + ulong(ks)*args.nb13;
    v += ulong(kh)*args.nb22 + ulong(ks)*args.nb23;
    idx += (ulong(stream%args.ne33)*args.ne31 + token%args.ne31)*args.n_kv_max_padded;
    threadgroup float * stats = shared;
    threadgroup float4 * parts = (threadgroup float4 *)(shared + 2*ROOM);
    // [key][two halves of the heads], one table per SIMD group, first the scores and then the weights
    threadgroup float4 * table = (threadgroup float4 *)(shared + 258*ROOM) + sg*32*2;
    float S[Q], M[Q];
    half4 query[Q][2];
    float4 result[Q][2];
    FOR_UNROLL (short h = 0; h < Q; ++h) {
        S[h] = 0; M[h] = -FLT_MAX/2;
        FOR_UNROLL (short j = 0; j < 2; ++j) {
            query[h][j] = half4(((device const float4 *)(q + h*args.nb02))[lane + j*32]);
            result[h][j] = float4(0);
        }
    }
    for (int block = sg*32; block < args.ne11; block += NSG*32) {
        const int entry = idx[block + lane];
        const bool live = entry != -1;
        const int count = simd_sum(int(live));
        if (count == 0) break;
        const float bias = !live ? -MAXHALF : float(as_type<half>(ushort(uint(entry) >> 16)));
        if (simd_max(bias) <= -MAXHALF) continue;
        const uint row = uint(entry) & 0xffffu, kpos = row*uint(args.nb11), vpos = row*uint(args.nb21);
        for (short batch = 0; batch < count; batch += 4) {
            float4 part[Q];
            FOR_UNROLL (short c = 0; c < 4; ++c) {
                const short col = batch + c;
                device const half4 * src = (device const half4 *)(k + simd_shuffle(kpos, ushort(col < count ? col : 0))) + lane;
                const float4 a = float4(src[0]), b = float4(src[32]);
                FOR_UNROLL (short h = 0; h < Q; ++h) part[h][c] = quad_sum(dot(a, float4(query[h][0])) + dot(b, float4(query[h][1])));
            }
            float sum[Q];
            FOR_UNROLL (short h = 0; h < Q; ++h) sum[h] = mp_exact_finish(mp_exact_take(part[h], lane & 3));
            // Rows past `count` are written but never read.
            if (lane < 4) FOR_UNROLL (short g = 0; g < 2; ++g) table[(batch + lane)*2 + g] = float4(sum[4*g], sum[4*g + 1], sum[4*g + 2], sum[4*g + 3]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float prob[Q];
        FOR_UNROLL (short g = 0; g < 2; ++g) {
            const float4 mine = lane < count ? table[lane*2 + g] : float4(0);
            FOR_UNROLL (short u = 0; u < 4; ++u) prob[4*g + u] = mine[u];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        FOR_UNROLL (short h = 0; h < Q; ++h) {
            const float x = fma(prob[h], args.scale, bias);
            const float prev = M[h];
            M[h] = simd_max(max(prev, x));
            const float scale = exp(prev - M[h]);
            prob[h] = exp(x - M[h]);
            S[h] = S[h]*scale + simd_sum(prob[h]);
            // Rounded before the next block is added, like the reference.
            FOR_UNROLL (short j = 0; j < 2; ++j) result[h][j] = fma(result[h][j], float4(scale), float4(0));
        }
        FOR_UNROLL (short g = 0; g < 2; ++g) table[lane*2 + g] = float4(prob[4*g], prob[4*g + 1], prob[4*g + 2], prob[4*g + 3]);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        float4 values[Q][2] = {};
        device const half4 * src = (device const half4 *)(v + simd_shuffle(vpos, 0)) + lane;
        half4 next0 = src[0], next1 = src[32];
        #pragma unroll 4
        for (short col = 0; col < count; ++col) {
            const float4 a = float4(next0), b = float4(next1);
            src = (device const half4 *)(v + simd_shuffle(vpos, ushort(min(int(col) + 1, count - 1)))) + lane;   // one row ahead
            next0 = src[0]; next1 = src[32];
            FOR_UNROLL (short g = 0; g < 2; ++g) {
                const float4 w = table[col*2 + g];
                FOR_UNROLL (short u = 0; u < 4; ++u) { values[4*g + u][0] += a*w[u]; values[4*g + u][1] += b*w[u]; }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        FOR_UNROLL (short h = 0; h < Q; ++h) FOR_UNROLL (short j = 0; j < 2; ++j) result[h][j] += values[h][j];
    }
    for (short r = NSG/2; r > 0; r >>= 1) FOR_UNROLL (short offset = 0; offset < Q; offset += SLICE) {
        if (sg >= r && sg < 2*r) FOR_UNROLL (short u = 0; u < SLICE; ++u) {
            const int h = offset + u, slot = (sg - r)*SLICE + u;
            if (lane == 0) { stats[2*slot] = M[h]; stats[2*slot + 1] = S[h]; }
            FOR_UNROLL (short j = 0; j < 2; ++j) parts[slot*64 + j*32 + lane] = result[h][j];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg < r) FOR_UNROLL (short u = 0; u < SLICE; ++u) {
            const int h = offset + u, slot = sg*SLICE + u;
            const float other = stats[2*slot], next = max(M[h], other), a = exp(M[h] - next), b = exp(other - next);
            S[h] = S[h]*a + stats[2*slot + 1]*b;
            M[h] = next;
            FOR_UNROLL (short j = 0; j < 2; ++j) result[h][j] = result[h][j]*a + parts[slot*64 + j*32 + lane]*b;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    if (sg == 0) FOR_UNROLL (short h = 0; h < Q; ++h) {
        const ulong at = (ulong(stream)*args.ne2 + token)*args.ne1 + head0 + h;
        const float scale = S[h] == 0.0f ? 0.0f : 1.0f/S[h];
        FOR_UNROLL (short j = 0; j < 2; ++j) dst[at*64 + j*32 + lane] = result[h][j]*scale;
    }
}
"""
DELTA = r"""
// Gated delta net, 128 x 128 state, one gate per head, one state kept. Eight state rows per SIMD group.
kernel void kernel_mp_exact_delta(constant ggml_metal_kargs_gated_delta_net & args [[buffer(0)]],
        device const char * q [[buffer(1)]], device const char * k [[buffer(2)]], device const char * v [[buffer(3)]],
        device const float * g [[buffer(4)]], device const float * b [[buffer(5)]], device const float * s [[buffer(6)]],
        device float * dst [[buffer(7)]], device float * dst_fuse [[buffer(8)]],
        device const char * pk [[buffer(9)]], device const char * pv [[buffer(10)]], device const char * pgb [[buffer(11)]],
        device const int * n_rep [[buffer(12)]],
        uint3 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]],
        ushort groups [[simdgroups_per_threadgroup]]) {
    constexpr short D = 128, R = 8;
    const uint seq = tg.z, head = tg.y, row = (tg.x*groups + sg)*R;
    const uint state = ((seq*args.ne21 + head)*D + row)*D + lane*4, base = seq*args.ne22*args.ne21 + head;
    const float scale = 1.0f / sqrt((float)D);
    device const float * query = (device const float *)(q + seq*args.nb03 + (head%args.ne01)*args.nb01) + lane*4;
    device const float * key = (device const float *)(k + seq*args.nb13 + (head%args.ne11)*args.nb11) + lane*4;
    device const float * val = (device const float *)(v + seq*args.nb23 + head*args.nb21) + row;
    device float * y = dst + base*D + row;
    device float * last = args.nb_out > 0 ? dst_fuse : dst + args.ne22*args.ne21*D*args.ne23;
    float4 acc[R];
    FOR_UNROLL (short r = 0; r < R; ++r) acc[r] = *(device const packed_float4 *)(s + state + r*D);
    if (args.n_pend > 0) {   // accepted history first
        const int pending = n_rep[seq];
        device const char * keys = pk + seq*args.nb63 + (head%args.ne11)*args.nb61;
        device const char * values = pv + seq*args.nb73 + head*args.nb71;
        device const char * gates = pgb + seq*args.nb83 + head*args.nb81;
        for (int i = 0; i < pending; ++i) {
            const float gain = exp(*(device const float *)(gates + i*args.nb82)), step = *(device const float *)(gates + (i + args.n_pend)*args.nb82);
            const float4 key4 = *(device const packed_float4 *)(keys + i*args.nb62 + lane*16);
            device const float * value = (device const float *)(values + i*args.nb72) + row;
            FOR_UNROLL (short r = 0; r < R; ++r) {
                acc[r] *= gain;
                float sum = 0;
                FOR_UNROLL (short j = 0; j < 4; ++j) sum += acc[r][j]*key4[j];
                acc[r] += key4*((value[r] - simd_sum(sum))*step);
            }
        }
        if (args.keep) FOR_UNROLL (short r = 0; r < R; ++r) *(device packed_float4 *)(last + state + r*D) = acc[r];
    }
    float next_decay = exp(g[base]), next_beta = b[base];
    float4 next_key = *(device const packed_float4 *)key, next_query = *(device const packed_float4 *)query;
    float next_value[R];
    FOR_UNROLL (short r = 0; r < R; ++r) next_value[r] = val[r];
    for (int t = 0; t < args.ne22; ++t) {
        const float decay = next_decay, beta = next_beta;
        const float4 kt = next_key, qt = next_query;
        float value[R];
        FOR_UNROLL (short r = 0; r < R; ++r) value[r] = next_value[r];
        if (t + 1 < args.ne22) {
            const uint p = base + (t + 1)*args.ne21;
            next_decay = exp(g[p]); next_beta = b[p];
            next_key = *(device const packed_float4 *)(key + (t + 1)*args.ns12);
            next_query = *(device const packed_float4 *)(query + (t + 1)*args.ns02);
            FOR_UNROLL (short r = 0; r < R; ++r) next_value[r] = val[(t + 1)*args.ns22 + r];
        }
        FOR_UNROLL (short f = 0; f < R; f += 4) {
            float4 part;
            FOR_UNROLL (short r = 0; r < 4; ++r) {
                acc[f + r] *= decay;
                float sum = 0;
                FOR_UNROLL (short j = 0; j < 4; ++j) sum += acc[f + r][j]*kt[j];
                part[r] = quad_sum(sum);
            }
            const float seen = mp_exact_finish(mp_exact_take(part, lane & 3));
            FOR_UNROLL (short r = 0; r < 4; ++r) {
                const float residual = (value[f + r] - quad_broadcast(seen, ushort(r)))*beta;
                acc[f + r] += kt*residual;
                float sum = 0;
                FOR_UNROLL (short j = 0; j < 4; ++j) sum += acc[f + r][j]*qt[j];
                part[r] = quad_sum(sum);
            }
            const float score = mp_exact_finish(mp_exact_take(part, lane & 3));
            if (lane < 4) y[t*args.ne21*D + f + lane] = score*scale;
        }
    }
    if (args.n_pend > 0 && args.keep) return;
    FOR_UNROLL (short r = 0; r < R; ++r) *(device packed_float4 *)(last + state + r*D) = acc[r];
}
"""
DELTA_PICK = r"""    // Long prompts: the same arithmetic with eight rows per SIMD group and four sums finished at once.
    if (ne20 == 128 && ne22 >= 1024 && op->src[3]->ne[0] == 1 && ggml_get_op_params_i32(op, 0) == 1 && op->src[0]->type == GGML_TYPE_F32 && (!pk || args.n_pend > 0)) {
        auto fast = mp_late_pipeline(ctx, "kernel_mp_exact_delta");
        if (fast.pipeline && ggml_metal_pipeline_max_theads_per_threadgroup(fast) >= 64) {
            @TRACE@
            ggml_metal_encoder_set_pipeline(enc, fast);
            ggml_metal_encoder_dispatch_threadgroups(enc, 8, ne21, ne23, 32, 2, 1);
            return n_fuse;
        }
    }

"""
INDEX = r"""
// Fast math may choose another order of these additions.
inline float mp_exact_masked(float4 p, float4 w, float mask) {
#pragma METAL fp math_mode(safe)
    // The order the reference compiles to (search on the CPU, run 141845): heads one after another, each fused, the mask last.
    return fma(p.w, w.w, fma(p.z, w.z, fma(p.y, w.y, p.x*w.x))) + mask;
}
// Sparse index, four heads, 128 wide: eight tokens and 64 keys per threadgroup, two tokens per 8 x 8 product.
kernel void kernel_mp_exact_index(constant ggml_metal_kargs_lightning_indexer & args [[buffer(0)]],
        device const char * q [[buffer(1)]], device const char * k [[buffer(2)]], device const char * w [[buffer(3)]],
        device const char * m [[buffer(4)]], device char * dst [[buffer(5)]],
        uint3 tg [[threadgroup_position_in_grid]], ushort t [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr short D = 128, T = 8, NSG = 8, KEYS = 8*NSG, THREADS = 32*NSG;
    const int key0 = tg.x*KEYS, mine = key0 + sg*8, first = tg.y*T, stream = tg.z;
    threadgroup half4 sk[KEYS*32], sq[T*4*32];
    for (short i = t; i < KEYS*32; i += THREADS)
        sk[i] = key0 + i/32 < args.n_kv ? half4(((device const float4 *)(k + (key0 + i/32)*args.nbk2 + stream*args.nbk3))[i%32]) : half4(0);
    for (short i = t; i < T*4*32; i += THREADS)
        sq[i] = first + i/128 < args.n_batch ? half4(((device const float4 *)(q + (first + i/128)*args.nbq2 + (i/32%4)*args.nbq1 + stream*args.nbq3))[i%32]) : half4(0);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_half8x8 mk[16];
    FOR_UNROLL (short i = 0; i < 16; ++i) simdgroup_load(mk[i], (threadgroup const half *)sk + sg*8*D + 8*i, D, 0, true);
    threadgroup float room[NSG*64];
    threadgroup float * p = room + sg*64;
    for (short b = 0; b < T && first + b < args.n_batch; b += 2) {
        simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8>(0.0f);
        FOR_UNROLL (short i = 0; i < 16; ++i) {
            simdgroup_half8x8 mq;
            simdgroup_load(mq, (threadgroup const half *)sq + b*4*D + 8*i, D, 0, false);
            simdgroup_multiply_accumulate(acc, mq, mk[i], acc);
        }
        simdgroup_store(acc, p, 8, 0, false);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const int token = first + b + lane/8, key = mine + lane%8;
        if (lane < 16 && token < args.n_batch && key < args.n_kv) {
            const float4 weight = *(device const packed_float4 *)(w + token*args.nbw1 + stream*args.nbw3);
            float4 part;
            FOR_UNROLL (short h = 0; h < 4; ++h) part[h] = max(p[(lane/8*4 + h)*8 + lane%8], 0.0f);
            const float mask = float(((device const half *)(m + token*args.nbm1 + (stream%args.mask_ne3)*args.nbm3))[key]);
            ((device float *)(dst + token*args.nb1 + stream*args.nb3))[key] = mp_exact_masked(part, weight, mask);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}
"""
INDEX_PICK = r"""    // The same products with two tokens per tile. Any other head count or key type keeps the kernel above.
    if (q->ne[1] == 4 && k->type == GGML_TYPE_F32 && q->nb[1] % 16 == 0 && q->nb[2] % 16 == 0 && k->nb[2] % 16 == 0 &&
        ggml_metal_get_buffer_id(q).offs % 16 == 0 && ggml_metal_get_buffer_id(k).offs % 16 == 0) {
        auto fast = mp_late_pipeline(ctx, "kernel_mp_exact_index");
        if (fast.pipeline && ggml_metal_pipeline_max_theads_per_threadgroup(fast) >= 256) {
            @TRACE@
            ggml_metal_encoder_set_pipeline(enc, fast);
            ggml_metal_encoder_dispatch_threadgroups(enc, (k->ne[2] + 63)/64, (q->ne[2] + 7)/8, q->ne[3], 256, 1, 1);
            return 1;
        }
    }

"""
PICK = r"""        // The same arithmetic with scores and weights in threadgroup memory. mp_packed already asks for eight heads,
        // 256-wide half keys and values, a shared mask without bias, sinks or caps, and at least 256 queries.
        if (mp_packed && has_mask && nsg == 4 && nwg == 1 && cfg.NE == 1) {
            auto fast = mp_late_pipeline(ctx, "kernel_mp_exact_attention");
            const size_t memory = 258*8*sizeof(float) + 4*32*8*sizeof(float);
            if (fast.pipeline && ggml_metal_pipeline_max_theads_per_threadgroup(fast) >= 128 && memory <= props_dev->max_theadgroup_memory_size) {
                @TRACE@
                ggml_metal_encoder_set_pipeline(enc, fast);
                ggml_metal_encoder_set_bytes   (enc, &args, sizeof(args), 0);
                ggml_metal_encoder_set_buffer  (enc, bid_src0, 1);
                ggml_metal_encoder_set_buffer  (enc, bid_k,    2);
                ggml_metal_encoder_set_buffer  (enc, bid_v,    3);
                ggml_metal_encoder_set_buffer  (enc, bid_dst,  7);
                ggml_metal_encoder_set_buffer  (enc, bid_idx,  8);
                ggml_metal_encoder_set_threadgroup_memory_size(enc, memory, 0);
                ggml_metal_encoder_dispatch_threadgroups(enc, ne02, (ne01 + 7)/8, ne03, 32, nsg, 1);
                return 1;
            }
        }

"""


def attention(src, audit):
    trace = r'std::fprintf(stderr, "MPTRACE EXACTATTENTION %d %d\n", int(ne11), int(ne01));' if audit else ""
    mark = "        auto pipeline = ggml_metal_library_get_pipeline_flash_attn_ext_vec(lib, op, "
    return {**src, HOST: replace_once(src[HOST], mark, PICK.replace("@TRACE@", trace) + mark), MATMUL: src[MATMUL] + ATTENTION}


def delta(src, audit):
    trace = r'std::fprintf(stderr, "MPTRACE EXACTDELTA %d %d\n", int(ne22), int(args.n_pend));' if audit else ""
    mark = "    const int nsg = pipeline.nsg;\n\n    const int rows = ne20 == 128"
    return {**src, HOST: replace_once(src[HOST], mark, DELTA_PICK.replace("@TRACE@", trace) + mark), MATMUL: src[MATMUL] + DELTA}


def index(src, audit):
    trace = r'std::fprintf(stderr, "MPTRACE EXACTINDEX %d %d\n", int(k->ne[2]), int(q->ne[2]));' if audit else ""
    mark = "    auto pipeline = ggml_metal_library_get_pipeline_lightning_indexer(ctx->lib, op);\n"
    host = replace_once(src[HOST], "    const int nbptg = OP_LIGHTNING_INDEXER_NBPTG;\n\n" + mark,
                        "    const int nbptg = OP_LIGHTNING_INDEXER_NBPTG;\n\n    ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);\n" + INDEX_PICK.replace("@TRACE@", trace) + mark)
    return {**src, HOST: host, MATMUL: src[MATMUL] + INDEX}


STEPS = {"attention": attention, "delta": delta, "index": index}


def apply(src, parts, audit=False):
    src = {**src, MATMUL: src[MATMUL] + FINISH}
    for part in parts:
        src = STEPS[part](src, audit)
    return src


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    name = next(m for m in PARTS if mode.startswith(m) and mode[len(m):] in ("", "Chain", "Release", "Audit"))
    kind = mode[len(name):]
    base = release.patch_sources(raw, "finalExactChain") if kind == "Release" else final.patch_sources(raw, "finalExactChain" if kind == "Chain" else "finalExact")
    return apply(base, PARTS[name], kind == "Audit")


def place(rental, mode):
    """Library and freeze A's worker in one folder, under a name of its own."""
    lib = rental.root / f"build-{mode}-{hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:8]}-library"
    dest = lib.with_name(lib.name.replace("-library", "-own"))
    if not dest.exists():
        if not lib.exists():
            plain = rental.root / f"build-{mode}"
            if plain.exists():
                plain.rename(plain.with_name(lib.name.replace("-library", "-before")))
            rental.stage(Path(__file__).stem.removeprefix("build_"), mode).rename(lib)
        release.build_worker(rental.root / "src", lib, dest)
    return dest


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
