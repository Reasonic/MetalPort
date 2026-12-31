"""museHalves: the GPU and the Neural Engine work on different pieces of a Muse prompt at once, on Macs without a GPU matrix unit. NOT bit-exact.

On top of fast mode, the next step after build_t_muse_share. There the Neural Engine rests while the GPU does the attention. Here a prompt of
more than 1,024 tokens is calculated in pieces of 1,024, layer by layer, and the GPU does the attention of one piece while the Neural Engine
does its rows of another piece's feed-forward products. build_modes --pieces builds it. It has two parts:
  graph()          libllama: the graph of Muse Glimmer in 2 to 4 pieces. Same operations and the same cache, another order. The last layer,
                   which needs only the output rows, takes all tokens together. Only with MP_SHARE set and one sequence. MP_HALVES=0: off.
  patch_sources()  Metal: a product returns before its Neural Engine rows are done. They are added just before a later node touches the result.
                   Pieces share the unpacked weights of a layer, and gate and up share the rounded inputs.
The numbers are those of build_t_muse_share: INT8 x INT8 with one scale for a token and for a row, and very large columns apart.
The order alone keeps every score bit of fast mode if nothing is fused or reordered. Otherwise other nodes get fused, which fast mode rounds.
Models for MP_SHARE come from models(). They have a fixed 1,024 tokens, so a piece uses the Neural Engine from 615 tokens on.
For tests: MP_SHARE_CPU=1 calculates the same sums on the CPU, MP_SHARE_TRACE=1 prints the times of each product and command buffer, and 2
gives each node a command buffer of its own. MP_PIECE sets the tokens of a piece.
Measured on an M4 Max with 32 GPU cores: 471 tokens/s at 2,048 tokens, fast mode 231. More than 15,872 rows of 6,656 columns slow the
Neural Engine down from 8.7 to 8.3 T products/s, and pieces of 512 tokens to 7.4.
"""
import os
from pathlib import Path
import subprocess

from . import build_modes as modes
from . import build_t_compact as compact
from . import build_t_m2_prompt as m2
from . import build_t_muse_share as share
from .build_moe import replace_once
from .build_prefill import HOST
from .build_prefill_v2 import MATMUL

MODE, BASE, TOKENS = "museHalves", "fastTileChain", 1024
ORDER = "ggml-metal-common.cpp"
HASHES = {**share.HASHES, ORDER: "b556954e9745a12b3581ac7557d49072a753c250bd15294dfbaa65cfbd868516"}
ROWS = {(6656, 19968): 15872, (19968, 6656): 5312}
PIECES_MOST = 4
NAMES = tuple(f"{columns}x{rows}.mlmodelc" for columns, rows in ROWS)
GRAPH, HEADER = "src/models/muse-glimmer.cpp", "src/models/models.h"

KEEP_ORDER = """// The graph in two pieces has an order of its own: it uses every feed-forward matrix twice. Reordered, attention would wait for the other piece.
static bool mp_in_pieces(const ggml_cgraph * gf) {
    if (!std::getenv("MP_SHARE")) return false;
    const ggml_tensor * first = nullptr;
    for (int i = 0; i < gf->n_nodes; ++i) {
        const auto * t = gf->nodes[i];
        if (t->op != GGML_OP_MUL_MAT || t->src[0]->op != GGML_OP_NONE || t->src[0]->type != GGML_TYPE_Q4_K || t->src[0]->ne[1] <= 2*t->src[0]->ne[0]) continue;
        if (!first) first = t->src[0];
        else if (t->src[0] == first) return true;
        else if (t->src[0]->ne[0] != first->ne[0]) return false;
        if (i > 200) break;
    }
    return false;
}
"""
DECLARE = """
// The Neural Engine's part of one product. at: places of large, steps, sizes, classes, bits and list in own.
struct mp_share_area { void * codes, * own, * weights, * scales, * sums, * few; int index, inputs, matrix, result, tokens, rows; size_t at[6]; };
enum { MP_SHARE_INPUTS = 4, MP_SHARE_MATRICES = 4, MP_SHARE_RESULTS = 6 };
bool mp_share_open(ggml_metal_encoder_t encoder, int columns, int rows, int tokens, struct mp_share_area * area);
void mp_share_place(struct mp_share_area * area);       // fills in the buffers of area's inputs, matrix and result
void mp_share_run (const void * area);
uint64_t mp_pair_now(void);         // number of the last hand-over
uint64_t mp_pair_graph(void);       // number of the graph
void mp_pair_join_at(ggml_metal_encoder_t encoder, uint64_t value);
void mp_share_note(const char * what);     // for MP_SHARE_TRACE: what the next command buffer holds
bool mp_share_fine(void);                  // MP_SHARE_TRACE=2: a command buffer for each node
"""
NOTES = """static char mp_share_notes[400];
static bool mp_share_traced(void) { static int on = -1; if (on < 0) on = getenv("MP_SHARE_TRACE") != NULL; return on; }
void mp_share_note(const char * what) { if (mp_share_traced()) { strlcat(mp_share_notes, what, sizeof(mp_share_notes)); strlcat(mp_share_notes, ",", sizeof(mp_share_notes)); } }
bool mp_share_fine(void) { static int on = -1; if (on < 0) { const char * v = getenv("MP_SHARE_TRACE"); on = v && v[0] == '2'; } return on; }
static void mp_share_watch(id<MTLCommandBuffer> cmd) {
    if (!mp_share_traced()) return;
    char * notes = strdup(mp_share_notes);
    mp_share_notes[0] = 0;
    [cmd addCompletedHandler:^(id<MTLCommandBuffer> c) { fprintf(stderr, "MPTRACE GPU %.3f %.3f %s\\n", c.GPUStartTime*1e3, c.GPUEndTime*1e3, notes); free(notes); }];
}
"""
EVENTS = """static uint64_t mp_pair_graphs;
uint64_t mp_pair_now(void) { return mp_pair.value; }
uint64_t mp_pair_graph(void) { return mp_pair_graphs; }
void mp_pair_join_at(ggml_metal_encoder_t encoder, uint64_t value) {
    const uint64_t last = mp_pair.value;
    mp_pair.value = value;
    mp_pair_cut(encoder, false);
    mp_pair.value = last;
}
"""
_code = share.DEVICE_CODE
_head = _code[:_code.index("static struct mp_share_side {")]
_surface = _code[_code.index("// Memory that the GPU and the Neural Engine use without a copy."):_code.index("static bool mp_share_load(")]
_plan = _code[_code.index("        NSError * error = nil;\n        NSURL * path"):_code.index("        struct mp_share_area * a = &s->area;")]
DEVICE_CODE = _head + r"""
struct mp_share_memory { MLMultiArray * array; void * buffer, * base, * more; };
static struct mp_share_side {
    int columns, rows, tokens; bool tried, ready, cpu; size_t at[6]; MLModel * model;
    struct mp_share_memory inputs[MP_SHARE_INPUTS], matrices[MP_SHARE_MATRICES], results[MP_SHARE_RESULTS];
} mp_share_sides[2];
static bool mp_share_off = false;

""" + _surface + r"""static bool mp_share_load(struct mp_share_side * s, id<MTLDevice> device, int columns, int rows, const char * folder) {
    if (@available(macOS 26, *)) {
""" + _plan + r"""        const int M = s->rows = w[0].intValue, N = s->tokens = x[0].intValue;
        const size_t tiles = (N + 127)/128, most = columns > 8192 ? 128 : 64;
        const size_t sizes[6] = {N*most*2, (size_t) N*8, (size_t) N*4, tiles*columns*2, tiles*columns/8, tiles*most*4};
        size_t total = 0;
        for (int i = 0; i < 6; ++i) { s->at[i] = total; total += (sizes[i] + 255)/256*256; }
        const int large = columns > 8192;       // two layers are under way at once: gate and up of both, down of both
        for (int i = 0; i < MP_SHARE_INPUTS; ++i) {
            struct mp_share_memory * m = &s->inputs[i];
            m->array = mp_share_surface(device, N, columns, true, &m->buffer, &m->base);
            m->more = [device newBufferWithLength:total options:MTLResourceStorageModePrivate];
            if (!m->array || !m->more) return false;
        }
        for (int i = 0; i < (large ? 2 : MP_SHARE_MATRICES); ++i) {
            struct mp_share_memory * m = &s->matrices[i];
            m->array = mp_share_surface(device, M, columns, true, &m->buffer, &m->base);
            m->more = [device newBufferWithLength:(size_t) M*4 options:MTLResourceStorageModePrivate];
            if (!m->array || !m->more) return false;
        }
        for (int i = 0; i < (large ? 4 : MP_SHARE_RESULTS); ++i) {
            struct mp_share_memory * m = &s->results[i];
            m->array = mp_share_surface(device, N, M, false, &m->buffer, &m->base);
            m->more = [device newBufferWithLength:(size_t) M*most*2*(large ? tiles : 1) options:MTLResourceStorageModePrivate];
            if (!m->array || !m->more) return false;
        }
        return true;
    }
    return false;
}

bool mp_share_open(ggml_metal_encoder_t encoder, int columns, int rows, int tokens, struct mp_share_area * area) {
    static const char * folder;
    static dispatch_once_t once;
    dispatch_once(&once, ^{ folder = getenv("MP_SHARE"); });
    if (!folder || mp_share_off || !((columns == 6656 && rows == 19968) || (columns == 19968 && rows == 6656))) return false;
    const int index = columns > 8192;
    struct mp_share_side * s = &mp_share_sides[index];
    if (!s->tried) {
        s->tried = true;
        s->columns = columns;
        @autoreleasepool { s->ready = mp_share_load(s, encoder->cmd.device, columns, rows, folder); }
        if (!s->ready) fprintf(stderr, "MetalPort: no Neural Engine for products of %d columns, the GPU does them\n", columns);
    }
    // A model has a fixed number of tokens, so its time does not shrink with a shorter prompt.
    if (!s->ready || s->rows >= rows || tokens > s->tokens || tokens*10 < s->tokens*6) return false;
    area->index = index; area->tokens = s->tokens; area->rows = s->rows;
    memcpy(area->at, s->at, sizeof(s->at));
    return true;
}

void mp_share_place(struct mp_share_area * a) {
    struct mp_share_side * s = &mp_share_sides[a->index];
    a->codes = s->inputs[a->inputs].buffer; a->own = s->inputs[a->inputs].more;
    a->weights = s->matrices[a->matrix].buffer; a->scales = s->matrices[a->matrix].more;
    a->sums = s->results[a->result].buffer; a->few = s->results[a->result].more;
}

// The same whole sums on the CPU, times 2^-15.
static void mp_share_plain(int K, int M, int N, const int8_t * x, const int8_t * w, __fp16 * y) {
    const int R = 128;
    float * xs = malloc((size_t) N*K*4);
    vDSP_vflt8((const char *) x, 1, xs, 1, (size_t) N*K);
    dispatch_apply(M/64, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t r) {
        float * ws = malloc((size_t) 64*K*4), * out = malloc((size_t) R*64*4);
        vDSP_vflt8((const char *) w + r*64*K, 1, ws, 1, (size_t) 64*K);
        for (int n = 0; n < N; n += R) {
            cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, R, 64, K, 1.f/32768, xs + (size_t) n*K, K, ws, K, 0, out, 64);
            for (int i = 0; i < R; ++i) for (int j = 0; j < 64; ++j) y[(size_t) (n + i)*M + r*64 + j] = out[i*64 + j];
        }
        free(ws); free(out);
    });
    free(xs);
}

void mp_share_run(const void * raw) {
    const struct mp_share_area * a = raw;
    struct mp_share_side * s = &mp_share_sides[a->index];
    const struct mp_share_memory * x = &s->inputs[a->inputs], * w = &s->matrices[a->matrix], * y = &s->results[a->result];
    static int trace = -1;
    if (trace < 0) trace = getenv("MP_SHARE_TRACE") != NULL;
    const double from = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)*1e-6;
    bool good = false;
    if (!s->cpu && !mp_share_off) @autoreleasepool {
        NSError * error = nil;
        MLDictionaryFeatureProvider * in = [[[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"x": x->array, @"w": w->array} error:&error] autorelease];
        MLPredictionOptions * to = [[MLPredictionOptions new] autorelease];
        to.outputBackings = @{@"y": y->array};
        id<MLFeatureProvider> r = in ? [s->model predictionFromFeatures:in options:to error:&error] : nil;
        good = r && [r featureValueForName:@"y"].multiArrayValue.pixelBuffer == y->array.pixelBuffer;
        if (!good) { mp_share_off = true; fprintf(stderr, "MetalPort: the Neural Engine failed, prompts stay on the GPU\n"); }
    }
    if (!good) mp_share_plain(s->columns, s->rows, s->tokens, x->base, w->base, y->base);
    if (trace) fprintf(stderr, "MPTRACE SHARE %d %d %d %s %.3f %.3f\n", s->columns, s->rows, s->tokens, good ? "NE" : "CPU", from, clock_gettime_nsec_np(CLOCK_UPTIME_RAW)*1e-6);
}
"""
HOST_CODE = r"""
// A product whose rows [first, pitch) come from the Neural Engine. They are added when a later node needs the result.
struct mp_share_steps {
    const ggml_tensor * op; mp_share_area a; ggml_metal_buffer_id w, x, dst; int K, N, pitch, first; uint64_t value;
    ggml_metal_buffer_id own(int i) const { return {a.own, a.at[i]}; }
    int most() const { return K > 8192 ? 128 : 64; }
    ggml_metal_buffer_id rows() const { auto r = w; r.offs += size_t(first)*(K/256)*144; return r; }
    void run(ggml_metal_op_t ctx, const char * name, int M, std::initializer_list<ggml_metal_buffer_id> b, int g0, int g1, int threads, int memory = 0) const {
        auto enc = ctx->enc;
        int dims[4] = {K, M, N, most()}, i = 1;
        ggml_metal_encoder_set_pipeline(enc, mp_late_pipeline(ctx, name));
        ggml_metal_encoder_set_bytes(enc, dims, sizeof(dims), 0);
        for (const auto & v : b) ggml_metal_encoder_set_buffer(enc, v, i++);
        if (memory) ggml_metal_encoder_set_threadgroup_memory_size(enc, memory, 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, g0, g1, 1, threads, 1, 1);
    }
    void prepare(ggml_metal_op_t ctx, bool inputs, bool matrix) const {
        const bool all = K <= 8192;
        const int tiles = (N + 127)/128;
        const auto next = [&] { ggml_metal_encoder_memory_barrier(ctx->enc); };
        const ggml_metal_buffer_id scales = {a.scales, 0};
        next();
        if (matrix) run(ctx, "kernel_mp_flat_rows_1", a.rows, {rows(), scales}, a.rows/64, 1, 64);
        if (inputs) run(ctx, "kernel_mp_apart_sizes", 0, {x, own(2)}, N, 1, 32);
        if (inputs || matrix) next();
        if (matrix) run(ctx, "kernel_mp_share_unpack", a.rows, {rows(), scales, {a.weights, 0}}, a.rows, 1, 32);
        if (!inputs) return;
        run(ctx, "kernel_mp_apart_peaks", 0, {x, own(2), own(3)}, K/256, tiles, 32);
        next();
        if (all) { run(ctx, "kernel_mp_apart_join", 0, {own(3)}, K/256, 1, 32); next(); }
        run(ctx, "kernel_mp_apart_pick", 0, {own(3), own(4), own(5)}, all ? 1 : tiles, 1, 32, 2048);
        next();
        run(ctx, all ? "kernel_mp_apart_inputs_all" : "kernel_mp_apart_inputs", 0, {x, own(4), own(5), {a.codes, 0}, own(0), own(1)}, N, 1, 32);
    }
    void collect(ggml_metal_op_t ctx) const {
        auto v = *this;
        v.N = K > 8192 ? (N + 127)/128 : 1;
        v.run(ctx, "kernel_mp_pieces_apart", a.rows, {rows(), own(5), {a.scales, 0}, {a.few, 0}}, a.rows, 1, 32);
    }
    void finish(ggml_metal_op_t ctx) const {
        auto to = dst;
        to.offs += size_t(first)*4;
        int more[2] = {pitch, K > 8192};
        ggml_metal_encoder_set_bytes(ctx->enc, more, sizeof(more), 8);
        run(ctx, "kernel_mp_pieces_add", a.rows, {{a.few, 0}, own(0), own(1), {a.scales, 0}, {a.sums, 0}, to}, (N + 63)/64, a.rows/32, 32, 64*32*4);
    }
};
// Only the thread that encodes a whole graph in order gets here, and starts afresh with every graph.
static struct mp_share_state {
    uint64_t graph = 0, turn = 0;
    std::vector<mp_share_steps> open;
    struct place { const void * key = nullptr; uint64_t used = 0; } inputs[2][MP_SHARE_INPUTS], matrices[2][MP_SHARE_MATRICES];
} mp_share_all;

// Joins the first count open products and adds their rows.
static void mp_share_join(ggml_metal_op_t ctx, size_t count) {
    auto & open = mp_share_all.open;
    if (!count) return;
    mp_pair_join_at(ctx->enc, open[count - 1].value);
    for (size_t i = 0; i < count; ++i) open[i].collect(ctx);
    ggml_metal_encoder_memory_barrier(ctx->enc);
    for (size_t i = 0; i < count; ++i) open[i].finish(ctx);
    open.erase(open.begin(), open.begin() + count);
    ggml_metal_op_concurrency_reset(ctx);
}
// Before a node is encoded: everything that it, or a node fused with it, reads or writes has to be complete.
static void mp_share_settle(ggml_metal_op_t ctx, int idx) {
    auto & open = mp_share_all.open;
    if (open.empty()) return;
    if (mp_share_all.graph != mp_pair_graph()) { open.clear(); return; }
    int nodes = 1;
    if (ctx->use_fusion()) ctx->can_fuse(idx, GGML_METAL_FUSION_FULL, &nodes);
    size_t need = 0;
    for (int j = 0; j < std::max(nodes, 1) && idx + j < ctx->n_nodes(); ++j) {
        const auto * node = ctx->node(idx + j);
        for (size_t i = need; i < open.size(); ++i) {
            bool apart = mp_apart(node, open[i].op);
            for (const auto * src : node->src) apart = apart && (!src || mp_apart(src, open[i].op));
            if (!apart) need = i + 1;
        }
    }
    mp_share_join(ctx, need);
}
// Finds places for a new product. Returns false where the memory holds what it needs already.
static void mp_share_find(ggml_metal_op_t ctx, const ggml_tensor * op, mp_share_area & a, bool & inputs, bool & matrix) {
    auto & all = mp_share_all;
    if (all.graph != mp_pair_graph()) { all = {}; all.graph = mp_pair_graph(); }
    const int k = a.index;
    const auto pick = [&](mp_share_state::place * places, int count, const void * key, int mp_share_area::* mine, bool & fresh) {
        ++all.turn;
        for (int i = 0; i < count; ++i) if (places[i].key == key) { places[i].used = all.turn; fresh = false; return i; }
        int oldest = 0;
        for (int i = 1; i < count; ++i) if (places[i].used < places[oldest].used) oldest = i;
        size_t need = 0;
        for (size_t i = 0; i < all.open.size(); ++i) if (all.open[i].a.index == k && all.open[i].a.*mine == oldest) need = i + 1;
        mp_share_join(ctx, need);
        places[oldest] = {key, all.turn};
        fresh = true;
        return oldest;
    };
    a.inputs = pick(all.inputs[k], MP_SHARE_INPUTS, op->src[1], &mp_share_area::inputs, inputs);
    a.matrix = pick(all.matrices[k], k ? 2 : MP_SHARE_MATRICES, op->src[0]->data, &mp_share_area::matrix, matrix);
    for (const int count = k ? 4 : MP_SHARE_RESULTS;;) {
        for (a.result = 0; a.result < count; ++a.result)
            if (std::none_of(all.open.begin(), all.open.end(), [&](const auto & o) { return o.a.index == k && o.a.result == a.result; })) break;
        if (a.result < count) break;
        mp_share_join(ctx, 1);
    }
    mp_share_place(&a);
}
"""
PLAN = """if (pair) {
        bool inputs = true, matrix = true;
        mp_share_find(ctx, op, area, inputs, matrix);
        mp_share_steps share = { op, area, ggml_metal_get_buffer_id(w), ggml_metal_get_buffer_id(x), ggml_metal_get_buffer_id(op), args.K, args.N, args.pitch, args.M - area.rows, 0 };
        args.M -= area.rows;
        share.prepare(ctx, inputs, matrix);
        mp_pair_start(enc, mp_share_run, &area, sizeof(area));
        share.value = mp_pair_now();
        mp_share_all.open.push_back(share);
    }"""


def patch_sources(raw, mode):
    if mode != MODE:
        raise ValueError(mode)
    src = modes.patch_sources(raw, BASE, pair=True)
    host = src[HOST]
    mark = "    // A sum with a residual of the same shape, read by nobody else before it is added.\n"
    host = replace_once(host, mark, share.OPEN.replace("out_is_plain(op) && ", "") + mark)
    host = replace_once(host, "    if (true && ctx->use_fusion() && idx + 1 < ctx->n_nodes() && ctx->mp_private(idx, 1)", "    if (!pair && ctx->use_fusion() && idx + 1 < ctx->n_nodes() && ctx->mp_private(idx, 1)")
    host = replace_once(host, share.fill(m2.PLAN), PLAN)
    host = replace_once(host, m2.START, "ggml_metal_encoder_memory_barrier(enc);")
    host = replace_once(host, "if (pair) mp_pair_join(enc);", "")
    host = replace_once(host, "static int mp_m2_encode(ggml_metal_op_t ctx, int idx) {", HOST_CODE + "static int mp_m2_encode(ggml_metal_op_t ctx, int idx) {")
    mark = "\n    if (!ctx->mp_has(ctx->mp_late, node)) mp_late_gate_plan(ctx, idx);\n"
    host = replace_once(host, mark, "\n    mp_share_settle(ctx, idx);\n    if (mp_share_fine() && mp_pair_ready()) { mp_pair_join_at(ctx->enc, 0); ggml_metal_op_concurrency_reset(ctx); }\n    mp_share_note(node->op == GGML_OP_MUL_MAT ? node->src[0]->name : ggml_op_desc(node));" + mark)
    host = replace_once(host, "static int ggml_metal_op_encode_impl(ggml_metal_op_t ctx, int idx) {\n", "static void mp_share_settle(ggml_metal_op_t ctx, int idx);\nstatic int ggml_metal_op_encode_impl(ggml_metal_op_t ctx, int idx) {\n")
    src[HOST] = host
    mark = "void ggml_graph_optimize(ggml_cgraph * gf) {\n"
    src[ORDER] = replace_once(src[ORDER], mark, KEEP_ORDER + mark + "    if (mp_in_pieces(gf)) return;\n")
    src[MATMUL] += share.kernels() + APART
    mark = "void mp_pair_join (ggml_metal_encoder_t encoder);\n"
    src[m2.DEVICE_H] = replace_once(src[m2.DEVICE_H], mark, mark + DECLARE)
    code = replace_once(src[m2.DEVICE], "void mp_pair_allow(void * list) { mp_pair.list = (NSMutableArray *) list; }\n",
                        "static uint64_t mp_pair_graphs;\nvoid mp_pair_allow(void * list) { mp_pair.list = (NSMutableArray *) list; if (list) ++mp_pair_graphs; }\n")
    code = replace_once(code, "static void mp_pair_cut(ggml_metal_encoder_t encoder, bool signal) {\n", NOTES + "static void mp_pair_cut(ggml_metal_encoder_t encoder, bool signal) {\n    mp_share_watch(encoder->cmd);\n")
    code = replace_once(code, "if (!signal) [next encodeWaitForEvent", "if (!signal && mp_pair.done) [next encodeWaitForEvent")
    src[m2.DEVICE] = code + EVENTS.replace("static uint64_t mp_pair_graphs;\n", "") + DEVICE_CODE
    return compact.share(src)


APART = r"""
#ifndef GGML_METAL_HAS_TENSOR
// The weights of the columns taken out, as 8-bit codes: most for each row, for all tokens or for each tile of 128. One SIMD group for a row,
// tile after tile, so the packed row is read from memory once.
kernel void kernel_mp_pieces_apart(constant mp_share_args & a [[buffer(0)]], device const block_q4_K * w [[buffer(1)]], device const uint * list [[buffer(2)]],
        device const float * scales [[buffer(3)]], device half * out [[buffer(4)]], uint row [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const int most = a.unused;
    w += ulong(row)*(a.K/256);
    const float to_codes = 256/scales[row];
    for (int t = 0; t < a.N; ++t) for (int i = lane; i < most; i += 32) {
        const uint p = list[t*most + i];
        half v = 0;
        if (p != MP_APART_NONE) {
            device const block_q4_K & from = w[p/256];
            const ushort step = ushort(rint(float(from.d)*(from.scales[0] & 63)*to_codes));
            const ushort zero = ushort(rint(128*256 + 128 - float(from.dmin)*(from.scales[4] & 63)*to_codes));
            v = half(int(((from.qs[p%256/2] >> (p%2*4) & 15)*step + zero) >> 8 & 255) - 128);
        }
        out[(ulong(t)*a.M + row)*most + i] = v;
    }
}
// As kernel_mp_split_add, with the weights of kernel_mp_pieces_apart.
kernel void kernel_mp_pieces_add(constant mp_share_args & a [[buffer(0)]], device const half * apart [[buffer(1)]],
        device const half * large [[buffer(2)]], device const float2 * steps [[buffer(3)]],
        device const float * scales [[buffer(4)]], device const half * sums [[buffer(5)]], device float * dst [[buffer(6)]],
        constant int2 & more [[buffer(8)]], threadgroup float * few [[threadgroup(0)]],
        uint2 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const int ra = tg.y*32, rb = tg.x*64, most = a.unused;
    apart += (ulong(more.y ? rb/128 : 0)*a.M + ra)*most;
    large += ulong(rb)*most;
    simdgroup_float8x8 sum[32];
    FOR_UNROLL (short i = 0; i < 32; ++i) sum[i] = make_filled_simdgroup_matrix<float, 8>(0.f);
    for (int k = 0; k < most; k += 8) {
        simdgroup_half8x8 ws[4], xs[8];
        FOR_UNROLL (short i = 0; i < 4; ++i) simdgroup_load(ws[i], apart + i*8*most + k, most, 0, true);
        FOR_UNROLL (short i = 0; i < 8; ++i) simdgroup_load(xs[i], large + i*8*most + k, most, 0, false);
        FOR_UNROLL (short i = 0; i < 32; ++i) simdgroup_multiply_accumulate(sum[i], xs[i/4], ws[i%4], sum[i]);
    }
    FOR_UNROLL (short i = 0; i < 32; ++i) simdgroup_store(sum[i], few + 8*(i%4) + 256*(i/4), 32, 0, false);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (short t = lane; t < 64; t += 32) {
        const float2 step = steps[rb + t];
        device const half * from = sums + ulong(rb + t)*a.M + ra;
        device float * to = dst + ulong(rb + t)*more.x + ra;
        for (short j = 0; j < 32; ++j) to[j] = (float(from[j])*32768*step.x + few[32*t + j]*step.y)*scales[ra + j];
    }
}
#endif
"""
PIECES = r"""
    // Pieces of the prompt in turn, so that the Neural Engine can work on one while the GPU works on another.
    // A piece needs the cache rows of the pieces before it, so they go through a layer in order. The last product of a piece
    // comes two steps after its first two: the Neural Engine then has the products of other pieces while the GPU prepares it.
    int first_layer = 0;
    const char * mp_halves = std::getenv("MP_HALVES");
    const char * mp_size = std::getenv("MP_PIECE");          // tokens in a piece, for trials
    const int size = mp_size ? std::max(64, std::atoi(mp_size)) : @TOKENS@;
    auto * kv = inp_attn->mctx;
    if (std::getenv("MP_SHARE") && (!mp_halves || std::strcmp(mp_halves, "0")) && n_tokens > size && n_tokens <= @MOST@*size && ubatch.n_seqs_unq == 1 && cparams.flash_attn &&
        !cparams.training && loras->empty() && inp_attn->self_attn_mask.raw && inp_attn->self_attn_mask_swa.raw &&
        inp_attn->self_attn_mask.raw->ne[1] == n_tokens && inp_attn->self_attn_mask_swa.raw->ne[1] == n_tokens &&
        !inp_attn->self_k_rot[0] && !inp_attn->self_k_rot_swa[0] && !model.layers[0].wqkv && hparams.f_clamp_kqv <= 0.0f && n_layer > 2) {
        struct piece { int64_t at, n; ggml_tensor * x, * pos, * sum, * f, * up, * gate, * down; } all[@MOST@] = {};
        const int count = (n_tokens + size - 1)/size, late = count > 2 ? 2 : 1;
        const auto part = [&](ggml_tensor * t, const piece & p) {     // some rows of a matrix, or some values of a list
            return ggml_n_dims(t) < 2 ? ggml_view_1d(ctx0, t, p.n, p.at*t->nb[0]) : ggml_view_2d(ctx0, t, t->ne[0], p.n, t->nb[1], p.at*t->nb[1]);
        };
        for (int i = 0; i < count; ++i) {
            auto & p = all[i];
            p.at = i*size;
            p.n = std::min<int64_t>(n_tokens - p.at, size);
            p.pos = part(inp_pos, p);
        }
        ggml_build_forward_expand(gf, inpL);
        for (int i = 0; i < count; ++i) all[i].x = part(inpL, all[i]);
        const auto attention = [&](piece & p, int il) {
            const auto & layer = model.layers[il];
            const bool swa = hparams.is_swa(il);
            const auto * cells = swa ? kv->get_swa() : kv->get_base();
            ggml_tensor * in = build_norm(p.x, layer.attn_norm, NULL, LLM_NORM_RMS, il);
            ggml_tensor * q = build_lora_mm(layer.wq, in), * k = build_lora_mm(layer.wk, in), * v = build_lora_mm(layer.wv, in), * open = build_lora_mm(layer.wqkv_gate, in);
            for (auto * t : {q, k, v, open}) ggml_build_forward_expand(gf, t);         // these can run side by side
            q = ggml_reshape_3d(ctx0, q, n_embd_head, n_head, p.n);
            k = ggml_reshape_3d(ctx0, k, n_embd_head, n_head_kv, p.n);
            v = ggml_reshape_3d(ctx0, v, n_embd_head, n_head_kv, p.n);
            q = build_rope(build_norm(q, layer.attn_q_norm, NULL, LLM_NORM_RMS, il), p.pos, il);
            k = build_rope(build_norm(k, layer.attn_k_norm, NULL, LLM_NORM_RMS, il), p.pos, il);
            for (auto * t : {q, k, v}) ggml_build_forward_expand(gf, t);
            ggml_build_forward_expand(gf, cells->cpy_k(ctx0, k, part(swa ? inp_attn->get_k_idxs_swa() : inp_attn->get_k_idxs(), p), il));
            ggml_build_forward_expand(gf, cells->cpy_v(ctx0, v, part(swa ? inp_attn->get_v_idxs_swa() : inp_attn->get_v_idxs(), p), il));
            const auto & mask = swa ? inp_attn->self_attn_mask_swa : inp_attn->self_attn_mask;      // rows: the cells to read, the same for all pieces
            ggml_tensor * out = build_attn_mha(q, cells->get_k(ctx0, il), cells->get_v(ctx0, il), part(mask.raw, p), mask.rows, nullptr, nullptr, nullptr, nullptr, 0, kq_scale, il,
                    cells->get_k_scale(il), cells->get_v_scale(il));
            cb(out, "attn_out", il);
            out = ggml_mul(ctx0, out, ggml_sigmoid(ctx0, open));
            out = ggml_mul(ctx0, ggml_rms_norm(ctx0, build_lora_mm(layer.wo, out), post_norm_eps), layer.attn_post_norm);
            p.sum = ggml_add(ctx0, out, p.x);
            cb(p.sum, "ffn_inp", il);
            p.f = build_norm(p.sum, layer.ffn_norm, NULL, LLM_NORM_RMS, il);
            ggml_build_forward_expand(gf, p.f);
        };
        const auto open = [&](piece & p, int il) {
            p.up = build_lora_mm(model.layers[il].ffn_up, p.f);
            p.gate = build_lora_mm(model.layers[il].ffn_gate, p.f);
            ggml_build_forward_expand(gf, p.up);
            ggml_build_forward_expand(gf, p.gate);
        };
        const auto middle = [&](piece & p, int il) {
            p.down = build_lora_mm(model.layers[il].ffn_down, ggml_swiglu_split(ctx0, p.gate, p.up));
            ggml_build_forward_expand(gf, p.down);
        };
        const auto close = [&](piece & p, int il) {
            ggml_tensor * out = ggml_mul(ctx0, ggml_rms_norm(ctx0, p.down, post_norm_eps), model.layers[il].ffn_post_norm);
            p.x = build_cvec(ggml_add(ctx0, out, p.sum), il);
            cb(p.x, "l_out", il);
            ggml_build_forward_expand(gf, p.x);
        };
        const auto join = [&] {
            ggml_tensor * whole = all[0].x;
            for (int i = 1; i < count; ++i) whole = ggml_concat(ctx0, whole, all[i].x, 1);
            ggml_build_forward_expand(gf, whole);
            return whole;
        };
        first_layer = n_layer - 1;
        // One step for each layer and piece. Draft models may ask for the input of a layer: the pieces of it, joined.
        const int steps = first_layer*count;
        for (int i = 0; i < steps + count; ++i) {
            const int il = i/count, k = i%count;
            if (il) close(all[k], il - 1);
            if (k == count - 1 && il < first_layer && il < int(cparams.embeddings_layer_inp.size()) && cparams.embeddings_layer_inp[il]) res->t_layer_inp[il] = il ? join() : inpL;
            if (i < steps) attention(all[k], il);
            if (const int j = i - late; j >= 0 && j < steps) middle(all[j%count], j/count);
            if (i < steps) open(all[k], il);
        }
        inpL = join();
        ggml_build_forward_expand(gf, inpL);
    }

    for (int il = first_layer; il < n_layer; ++il) {
"""


def graph(text, tokens=TOKENS):
    text = replace_once(text, "    for (int il = 0; il < n_layer; ++il) {\n        // expose", PIECES.lstrip("\n").replace("@TOKENS@", str(tokens)).replace("@MOST@", str(PIECES_MOST)) + "        // expose")
    return replace_once(text, '#include "models.h"\n', '#include "models.h"\n#include "llama-kv-cache.h"\n#include "llama-kv-cache-iswa.h"\n\n#include <cstdlib>\n#include <cstring>\n')


def header(text):
    """Room for the nodes of all pieces."""
    mark = "struct llama_model_muse_glimmer : public llama_model_base {\n"
    return replace_once(text, mark, mark + "    uint32_t graph_nodes_per_tensor() const override { return 32; }\n")


def sources():
    """The changed files of llama.cpp itself, for build_replay_prune."""
    return {GRAPH: graph, HEADER: header}


def models(folder, tool, rows=ROWS, tokens=TOKENS):
    """The two Core ML models, compiled for MP_SHARE. tool is a folder for the program that writes them."""
    from . import t_muse_ane
    folder, tool = Path(folder).resolve(), Path(tool).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    if t_muse_ane.main(tool, "build").returncode:
        raise SystemExit("the tool does not build")
    for (columns, total), part in rows.items():
        env = {**os.environ, "MP_SHAPE": f"{columns},{part}", "MP_TOKENS": str(tokens), "MP_KEEP": str(folder / f"{columns}x{total}.mlmodelc"), "MP_RUNS": "60"}
        print(subprocess.run([tool / "t_muse_ane", tool, "pack"], env=env, check=True, text=True, capture_output=True).stdout, end="")
