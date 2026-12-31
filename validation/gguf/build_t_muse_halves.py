"""museHalves: the GPU and the Neural Engine work on different pieces of a Muse prompt at once, on Macs without a GPU matrix unit. NOT bit-exact.

On top of fast mode, the next step after build_t_muse_share. There the Neural Engine rests while the GPU does the attention. Here a prompt of
more than 1,024 tokens is calculated in pieces of 1,024, layer by layer, and the GPU does the attention of one piece while the Neural Engine
does its rows of another piece's feed-forward products. The matrix unit of the processor cores takes some rows too, see build_t_cores.
build_modes --pieces builds it. It has two parts:
  graph()          libllama: the graph of Muse Glimmer in 2 to 4 pieces. Same operations and the same cache, another order. The last layer,
                   which needs only the output rows, takes all tokens together. Only with MP_SHARE set and one sequence. MP_HALVES=0: off.
  patch_sources()  Metal: a product returns before its Neural Engine rows are done. They are added just before a later node touches the result.
                   Pieces share the unpacked weights of a layer, and gate and up share the rounded inputs.
The numbers are those of build_t_muse_share: INT8 x INT8 with one scale for a token and for a row, and very large columns apart.
The order alone keeps every score bit of fast mode if nothing is fused or reordered. Otherwise other nodes get fused, which fast mode rounds.
Models for MP_SHARE come from models(): two for pieces of 1,024 tokens and two for up to 640. A model takes the same time for fewer tokens.
So a prompt in one piece uses the Neural Engine from 430 tokens on, the last piece of a longer one from 256, and from 65 the processor helps.
Scratch memory of a product is reserved only for the rows that stay on the GPU. If the Neural Engine cannot start after all, llama.cpp's own
kernel does all rows. The scores stay right, but reading is slower than in fast mode without this: 198 instead of 331 tokens/s.
For tests: MP_SHARE_CPU=1 calculates the same sums on the CPU, MP_SHARE_TRACE=1 prints the times of each product and command buffer, and 2
gives each node a command buffer of its own. MP_PIECE sets the tokens of a piece, MP_SHARE_CORES=4864,1792 the processor's rows, 0,0 for none,
and MP_SHARE_FEW the tokens from which it helps.
Measured on an M4 Max with 32 GPU cores and build_t_m2_together: 596 tokens/s at 3,900 tokens, without that part and with other rows 562,
without the processor about 390, fast mode without --pieces 226. More than
15,872 rows of 6,656 columns slow the Neural Engine down from 8.7 to 8.3 T products/s, and pieces of 512 tokens to 7.4.
"""
import os
from pathlib import Path
import subprocess

from . import build_modes as modes
from . import build_t_compact as compact
from . import build_t_cores as cores
from . import build_t_m2_prompt as m2
from . import build_t_muse_share as share
from .build_moe import replace_once
from .build_prefill import HOST
from .build_prefill_v2 import MATMUL

MODE, BASE, TOKENS, SMALL = "museHalves", "fastTileChain", 1024, 640       # tokens of a piece, and of a small one
LEAST, SINGLE, FEW = 256, 430, 65       # tokens: with fewer than LEAST, or SINGLE for a prompt in one piece, the Neural Engine does not help, with fewer than FEW the processor neither
ORDER = "ggml-metal-common.cpp"
HASHES = {**share.HASHES, ORDER: "b556954e9745a12b3581ac7557d49072a753c250bd15294dfbaa65cfbd868516"}
ROWS = {(6656, 19968): 12288, (19968, 6656): 4864}         # with the processor's rows all of the down product: the GPU is slow at few rows of many columns
SMALL_ROWS = {(6656, 19968): 12032, (19968, 6656): 3840}         # of those, what a small piece uses
M5_ROWS, M5_SMALL_ROWS = {(6656, 19968): 12288, (19968, 6656): 4096}, {(6656, 19968): 12032, (19968, 6656): 3840}      # its GPU is faster at products. The program reads the rows from the model
CORES = 4864, 1792       # rows of the same products for the processor's matrix unit, if it has one
PIECES_MOST = 4
NAMES = tuple(f"{columns}x{rows}{size}.mlmodelc" for size in ("", "-small") for columns, rows in ROWS)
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
// alone: a short product, of which only the processor gets a part. The first idle rows of weights are unpacked for larger pieces only. The last cores rows are for the processor's matrix unit, in memory of their own. fresh: what its packed copies need, see mp_cores_run.
struct mp_share_area { void * codes, * own, * weights, * scales, * sums, * few, * core_weights, * core_sums; int index, inputs, matrix, result, tokens, rows, cores, idle, fresh; bool alone; size_t at[6]; };
enum { MP_SHARE_INPUTS = 4, MP_SHARE_MATRICES = 4, MP_SHARE_RESULTS = 6 };
bool mp_share_open(ggml_metal_encoder_t encoder, int columns, int rows, int tokens, bool pieces, struct mp_share_area * area);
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
_plan = replace_once(_code[_code.index("        NSError * error = nil;\n        NSURL * path"):_code.index("        struct mp_share_area * a = &s->area;")],
                     '@"%s/%dx%d.mlmodelc", folder, columns, rows]', '@"%s/%dx%d%s.mlmodelc", folder, columns, rows, like ? "-small" : ""]')
DEVICE_CODE = _head + r"""
struct mp_share_memory { MLMultiArray * array; void * buffer, * base, * more; id<MTLBuffer> core; int8_t * packed; };
static struct mp_share_side {
    int columns, rows, tokens, cores, idle; bool tried, ready, cpu; size_t at[6]; MLModel * model;
    struct mp_share_memory inputs[MP_SHARE_INPUTS], matrices[MP_SHARE_MATRICES], results[MP_SHARE_RESULTS];
} mp_share_sides[4];      // [columns > 8192] for pieces of 1,024 tokens, then the same for the small model
static bool mp_share_off = false;

""" + _surface + r"""// like: the side for large pieces, whose weights a small one uses too. NULL if this is the large one.
static bool mp_share_load(struct mp_share_side * s, const struct mp_share_side * like, id<MTLDevice> device, int columns, int rows, const char * folder) {
    if (@available(macOS 26, *)) {
""" + _plan + r"""        NSArray<NSNumber *> * y = s->model.modelDescription.outputDescriptionsByName[@"y"].multiArrayConstraint.shape;
        const int whole = w[0].intValue, N = s->tokens = x[0].intValue, M = s->rows = y.count == 2 ? y[1].intValue : 0;   // it may use only the last rows of the weights
        s->idle = whole - M;
        if (M <= 0 || s->idle < 0 || (!like && s->idle) || (like && (!like->ready || like->rows != whole))) return false;
        const size_t tiles = (N + 127)/128, most = columns > 8192 ? 128 : 64;
        const size_t sizes[6] = {N*most*2, (size_t) N*8, (size_t) N*4, tiles*columns*2, tiles*columns/8, tiles*most*4};
        size_t total = 0;
        for (int i = 0; i < 6; ++i) { s->at[i] = total; total += (sizes[i] + 255)/256*256; }
        const char * trial = getenv("MP_SHARE_CORES");      // rows of both products, for trials
        int more[2] = {@CORES@};
        if (trial) sscanf(trial, "%d,%d", &more[0], &more[1]);
        const int all = s->cores = mp_cores_ready() ? MAX(0, MIN(more[columns > 8192], rows - whole))/64*64 : 0;
        const int large = columns > 8192;       // two layers are under way at once: gate and up of both, down of both
        for (int i = 0; i < MP_SHARE_INPUTS; ++i) {
            struct mp_share_memory * m = &s->inputs[i];
            m->array = mp_share_surface(device, N, columns, true, &m->buffer, &m->base);
            m->more = [device newBufferWithLength:total options:MTLResourceStorageModePrivate];
            if (!m->array || !m->more) return false;
            if (all && posix_memalign((void **) &m->packed, 16384, (size_t) N*columns)) return false;
        }
        if (like) memcpy(s->matrices, like->matrices, sizeof(s->matrices));
        else for (int i = 0; i < (large ? 2 : MP_SHARE_MATRICES); ++i) {
            struct mp_share_memory * m = &s->matrices[i];
            m->array = mp_share_surface(device, M, columns, true, &m->buffer, &m->base);
            m->more = [device newBufferWithLength:(size_t) (M + all)*4 options:MTLResourceStorageModePrivate];
            if (!m->array || !m->more) return false;
            if (all && (posix_memalign((void **) &m->packed, 16384, (size_t) all*columns) || !(m->core = [device newBufferWithLength:(size_t) all*columns options:MTLResourceStorageModeShared]))) return false;
        }
        for (int i = 0; i < (large ? 4 : MP_SHARE_RESULTS); ++i) {
            struct mp_share_memory * m = &s->results[i];
            m->array = mp_share_surface(device, N, M, false, &m->buffer, &m->base);
            m->more = [device newBufferWithLength:(size_t) (M + all)*most*2*(large ? tiles : 1) options:MTLResourceStorageModePrivate];
            if (!m->array || !m->more) return false;
            if (all && !(m->core = [device newBufferWithLength:(size_t) all*N*2 options:MTLResourceStorageModeShared])) return false;
        }
        return true;
    }
    return false;
}

bool mp_share_open(ggml_metal_encoder_t encoder, int columns, int rows, int tokens, bool pieces, struct mp_share_area * area) {
    static const char * folder;
    static dispatch_once_t once;
    dispatch_once(&once, ^{ folder = getenv("MP_SHARE"); });
    if (!folder || mp_share_off || !((columns == 6656 && rows == 19968) || (columns == 19968 && rows == 6656))) return false;
    // A model has a fixed number of tokens, so its time does not shrink with a shorter prompt. Below @LEAST@ tokens only the processor helps,
    // and below @SINGLE@ if there is no other piece that the GPU can work on meanwhile.
    static int few = -1;
    if (few < 0) few = getenv("MP_SHARE_FEW") ? atoi(getenv("MP_SHARE_FEW")) : @FEW@;       // for trials
    const bool alone = tokens < (pieces ? @LEAST@ : @SINGLE@);
    if (alone && (tokens < few || !mp_cores_ready())) return false;
    struct mp_share_side * s = NULL;
    for (int small = 0; small < (tokens <= @SMALL@ ? 2 : 1); ++small) {
        const int index = (columns > 8192) + 2*small;
        struct mp_share_side * t = &mp_share_sides[index];
        if (!t->tried) {
            t->tried = true;
            t->columns = columns;
            @autoreleasepool { t->ready = mp_share_load(t, small ? s : NULL, encoder->cmd.device, columns, rows, folder); }
            if (!t->ready) fprintf(stderr, "MetalPort: no Neural Engine for products of %d columns and up to %d tokens, the GPU does them\n", columns, small ? @SMALL@ : @TOKENS@);
        }
        if (t->ready || !small) { s = t; area->index = index; }
    }
    if (!s->ready || s->idle + s->rows + s->cores > rows || tokens > s->tokens || (alone && !s->cores)) return false;
    area->tokens = (tokens + 31)/32*32; area->cores = s->cores; area->alone = alone; area->idle = s->idle + (alone ? s->rows : 0); area->rows = s->cores + (alone ? 0 : s->rows);
    memcpy(area->at, s->at, sizeof(s->at));
    return true;
}

void mp_share_place(struct mp_share_area * a) {
    struct mp_share_side * s = &mp_share_sides[a->index];
    a->codes = s->inputs[a->inputs].buffer; a->own = s->inputs[a->inputs].more;
    a->weights = s->matrices[a->matrix].buffer; a->scales = s->matrices[a->matrix].more;
    a->sums = s->results[a->result].buffer; a->few = s->results[a->result].more;
    a->core_weights = s->matrices[a->matrix].core; a->core_sums = s->results[a->result].core;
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
    dispatch_group_t cores = a->cores ? dispatch_group_create() : NULL;
    __block double cores_end = 0;
    if (cores) dispatch_group_async(cores, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^{
        mp_cores_run(s->columns, a->cores, a->tokens, x->base, w->core.contents, x->packed, w->packed, a->fresh, y->core.contents);
        cores_end = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)*1e-6;
    });
    bool good = a->alone;
    if (!good && !s->cpu && !mp_share_off) @autoreleasepool {
        NSError * error = nil;
        MLDictionaryFeatureProvider * in = [[[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"x": x->array, @"w": w->array} error:&error] autorelease];
        MLPredictionOptions * to = [[MLPredictionOptions new] autorelease];
        to.outputBackings = @{@"y": y->array};
        id<MLFeatureProvider> r = in ? [s->model predictionFromFeatures:in options:to error:&error] : nil;
        good = r && [r featureValueForName:@"y"].multiArrayValue.pixelBuffer == y->array.pixelBuffer;
        if (!good) { mp_share_off = true; fprintf(stderr, "MetalPort: the Neural Engine failed, prompts stay on the GPU\n"); }
    }
    if (!good) mp_share_plain(s->columns, s->rows, s->tokens, x->base, (const int8_t *) w->base + (size_t) s->idle*s->columns, y->base);
    const double to = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)*1e-6;
    if (cores) { dispatch_group_wait(cores, DISPATCH_TIME_FOREVER); dispatch_release(cores); }
    if (trace && a->cores) fprintf(stderr, "MPTRACE CORES %d %d %d %.3f %.3f\n", s->columns, a->cores, a->tokens, from, cores_end);
    if (trace && !a->alone) fprintf(stderr, "MPTRACE SHARE %d %d %d %s %.3f %.3f\n", s->columns, s->rows, s->tokens, good ? "NE" : "CPU", from, to);
}
"""
HOST_CODE = r"""
// A product whose rows [first, pitch) come from the Neural Engine. They are added when a later node needs the result.
struct mp_share_steps {
    const ggml_tensor * op; mp_share_area a; ggml_metal_buffer_id w, x, dst; int K, N, pitch, first; uint64_t value;
    int skip = 0;       // rows in weights and scales before these
    ggml_metal_buffer_id own(int i) const { return {a.own, a.at[i]}; }
    int most() const { return K > 8192 ? 128 : 64; }
    ggml_metal_buffer_id rows() const { auto r = w; r.offs += size_t(first)*(K/256)*144; return r; }
    // 0: the rows of the Neural Engine, 1: those of the processor
    template<typename F> void parts(F && each) const {
        for (int p = a.alone ? 1 : 0; p < (a.cores ? 2 : 1); ++p) {
            auto v = *this;
            v.a.rows = p ? a.cores : a.rows - a.cores;
            v.skip = a.idle + (p ? a.rows - a.cores : 0);
            if (p) { v.first += a.rows - a.cores; v.a.weights = a.core_weights; v.a.sums = a.core_sums; }
            each(v);
        }
    }
    ggml_metal_buffer_id scales() const { return {a.scales, size_t(skip)*4}; }
    ggml_metal_buffer_id few() const { return {a.few, size_t(skip - a.idle)*most()*2*(K > 8192 ? (N + 127)/128 : 1)}; }
    void run(ggml_metal_op_t ctx, const char * name, int M, std::initializer_list<ggml_metal_buffer_id> b, int g0, int g1, int threads, int memory = 0) const {
        auto enc = ctx->enc;
        int dims[4] = {K, M, N, most()}, i = 1;
        ggml_metal_encoder_set_pipeline(enc, mp_late_pipeline(ctx, name));
        ggml_metal_encoder_set_bytes(enc, dims, sizeof(dims), 0);
        for (const auto & v : b) ggml_metal_encoder_set_buffer(enc, v, i++);
        if (memory) ggml_metal_encoder_set_threadgroup_memory_size(enc, memory, 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, g0, g1, 1, threads, 1, 1);
    }
    mp_share_steps whole() const { auto v = *this; v.first -= a.idle; v.a.rows += a.idle; v.a.idle = 0; return v; }       // with the rows for larger pieces
    void flat(ggml_metal_op_t ctx) const { run(ctx, "kernel_mp_flat_rows_1", a.rows, {rows(), scales()}, a.rows/64, 1, 64); }
    void unpack(ggml_metal_op_t ctx) const { run(ctx, "kernel_mp_share_unpack", a.rows, {rows(), scales(), {a.weights, 0}}, a.rows, 1, 32); }
    void prepare(ggml_metal_op_t ctx, bool inputs, bool matrix) const {
        const bool all = K <= 8192;
        const int tiles = (N + 127)/128;
        const auto next = [&] { ggml_metal_encoder_memory_barrier(ctx->enc); };
        next();
        if (matrix) whole().parts([&](const auto & v) { v.flat(ctx); });
        if (inputs) run(ctx, "kernel_mp_apart_sizes", 0, {x, own(2)}, N, 1, 32);
        if (inputs || matrix) next();
        if (matrix) whole().parts([&](const auto & v) { v.unpack(ctx); });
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
        v.run(ctx, "kernel_mp_pieces_apart", a.rows, {rows(), own(5), scales(), few()}, a.rows, 1, 32);
    }
    void finish(ggml_metal_op_t ctx) const {
        auto to = dst;
        to.offs += size_t(first)*4;
        int more[2] = {pitch, K > 8192};
        ggml_metal_encoder_set_bytes(ctx->enc, more, sizeof(more), 8);
        run(ctx, "kernel_mp_pieces_add", a.rows, {few(), own(0), own(1), scales(), {a.sums, 0}, to}, (N + 63)/64, a.rows/32, 32, 64*32*4);
    }
};
// Only the thread that encodes a whole graph in order gets here, and starts afresh with every graph.
static struct mp_share_state {
    uint64_t graph = 0, turn = 0;
    std::vector<mp_share_steps> open;
    uint64_t seen = 0; bool pieces = false;
    struct place { const void * key = nullptr; uint64_t used = 0; bool part = false; } inputs[4][MP_SHARE_INPUTS], matrices[2][MP_SHARE_MATRICES];        // both sizes of pieces share the weights
} mp_share_all;

// Does this graph read its prompt in pieces? Then it uses the same weights again soon.
static bool mp_share_pieces(ggml_metal_op_t ctx, const ggml_tensor * op) {
    auto & all = mp_share_all;
    if (all.seen == mp_pair_graph()) return all.pieces;
    all.seen = mp_pair_graph();
    int uses = 0;
    for (int i = 0; i < ctx->n_nodes() && uses < 2; ++i) uses += ctx->node(i)->op == GGML_OP_MUL_MAT && ctx->node(i)->src[0] == op->src[0];
    return all.pieces = uses > 1;
}
// Joins the first count open products and adds their rows.
static void mp_share_join(ggml_metal_op_t ctx, size_t count) {
    auto & open = mp_share_all.open;
    if (!count) return;
    mp_pair_join_at(ctx->enc, open[count - 1].value);
    for (size_t i = 0; i < count; ++i) open[i].parts([&](const auto & v) { v.collect(ctx); });
    ggml_metal_encoder_memory_barrier(ctx->enc);
    for (size_t i = 0; i < count; ++i) open[i].parts([&](const auto & v) { v.finish(ctx); });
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
    if (all.graph != mp_pair_graph()) { const auto seen = all.seen; const bool pieces = all.pieces; all = {}; all.graph = mp_pair_graph(); all.seen = seen; all.pieces = pieces; }
    const int side = a.index, k = side & 1;
    const auto pick = [&](mp_share_state::place * places, int count, const void * key, int mp_share_area::* mine, int same, bool & fresh) {
        ++all.turn;
        for (int i = 0; i < count; ++i) if (places[i].key == key && !(places[i].part && !a.alone)) { places[i].used = all.turn; fresh = false; return i; }
        int oldest = 0;
        for (int i = 1; i < count; ++i) if (places[i].used < places[oldest].used) oldest = i;
        size_t need = 0;
        for (size_t i = 0; i < all.open.size(); ++i) if ((all.open[i].a.index & same) == (side & same) && all.open[i].a.*mine == oldest) need = i + 1;
        mp_share_join(ctx, need);
        places[oldest] = {key, all.turn, a.alone && mine == &mp_share_area::matrix};      // part: only the processor's rows are there
        fresh = true;
        return oldest;
    };
    a.inputs = pick(all.inputs[side], MP_SHARE_INPUTS, op->src[1], &mp_share_area::inputs, 3, inputs);
    a.matrix = pick(all.matrices[k], k ? 2 : MP_SHARE_MATRICES, op->src[0]->data, &mp_share_area::matrix, 1, matrix);
    for (const int count = k ? 4 : MP_SHARE_RESULTS;;) {
        for (a.result = 0; a.result < count; ++a.result)
            if (std::none_of(all.open.begin(), all.open.end(), [&](const auto & o) { return o.a.index == side && o.a.result == a.result; })) break;
        if (a.result < count) break;
        mp_share_join(ctx, 1);
    }
    mp_share_place(&a);
}
// Starts the shared rows of a product, if there are any. Returns the number of rows that are left for the GPU.
static int mp_share_begin(ggml_metal_op_t ctx, const ggml_tensor * op) {
    const auto * w = op->src[0], * x = op->src[1];
    const struct { int K, M, N, pitch; } args = { int(w->ne[0]), int(w->ne[1]), int(x->ne[1]), int(w->ne[1]) };
    mp_share_area area = {};
    if (w->type != GGML_TYPE_Q4_K || !mp_pair_ready() || !mp_share_open(ctx->enc, args.K, args.M, args.N, mp_share_pieces(ctx, op), &area)) return args.M;
    const bool small = mp_compact_fits(op);
    bool inputs = true, matrix = true;
    mp_share_find(ctx, op, area, inputs, matrix);
    mp_share_steps share = { op, area, ggml_metal_get_buffer_id(w), ggml_metal_get_buffer_id(x), ggml_metal_get_buffer_id(op), args.K, args.N, args.pitch, args.M - area.rows, 0 };
    share.prepare(ctx, inputs, matrix);
    area.fresh = inputs | matrix << 1;
    mp_pair_start(ctx->enc, mp_share_run, &area, sizeof(area));
    share.value = mp_pair_now();
    mp_share_all.open.push_back(share);
    return args.M - area.rows;
}
// Short prompts and short ends of long ones, whose GPU rows go to llama.cpp's kernel.
static int mp_share_short(ggml_metal_op_t ctx, const ggml_tensor * op) {
    const auto * w = op->src[0], * x = op->src[1];
    if (!mp_m2_chip(ggml_metal_device_get_props(ctx->dev)) || w->type != GGML_TYPE_Q4_K || x->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 || op->view_src || op->src[2] || ggml_get_src_scale(op, 0) ||
        !ggml_is_matrix(w) || !ggml_is_matrix(x) || !ggml_is_contiguous(w) || !ggml_is_contiguous(x) || !ggml_is_contiguous(op) ||
        ggml_prec_get_src(op, 1) != GGML_PREC_UNDEFINED || uintptr_t(x->data) % 16 || uintptr_t(op->data) % 16) return int(w->ne[1]);
    return mp_share_begin(ctx, op);
}
"""
# Memory behind a product: only for the rows that stay on the GPU. For all rows it was 2.8 GB for each piece of the batch.
ROOM = """// The rows of a product that the GPU may have to calculate itself. Where the Neural Engine is not ready after all, llama.cpp's kernel does them, without this memory.
static int64_t mp_share_left(int64_t K, int64_t M, int64_t N) {
    static const bool on = std::getenv("MP_SHARE") != nullptr;
    if (!on || N < @LEAST@ || N > @TOKENS@ || !((K == 6656 && M == 19968) || (K == 19968 && M == 6656))) return M;
    static const bool cores = mp_cores_ready();
    return K == 6656 ? M - (N <= @SMALL@ ? @UP_SMALL@ : @UP@) - (cores ? @UP_CORES@ : 0) : M - (N <= @SMALL@ ? @DOWN_SMALL@ : @DOWN@) - (cores ? @DOWN_CORES@ : 0);
}
"""
FULL = "2*K*(M + (N + 63)/64*64) + "
PLAN = """if (pair) {
        args.M = mp_share_begin(ctx, op);
        if (!args.M) return 1;
    }"""


def room(text):
    """In both copies of mp_m2_scratch, the allocator's and the encoder's."""
    mark = "static size_t mp_m2_scratch(const ggml_tensor * op) {\n"
    (up, up_small, up_cores), (down, down_small, down_cores) = ((ROWS[k], SMALL_ROWS[k], n) for k, n in zip(ROWS, CORES))
    text = replace_once(text, mark, cores.fill(ROOM, LEAST=LEAST, TOKENS=TOKENS, SMALL=SMALL, UP=up, UP_SMALL=up_small, UP_CORES=up_cores,
                                               DOWN=down, DOWN_SMALL=down_small, DOWN_CORES=down_cores) + mark)
    # The last part was for rows of the CPU in another experiment, whose code is not in this build.
    start = text.index(FULL)
    return text[:start] + "2*K*((w->type == GGML_TYPE_Q4_K ? mp_share_left(K, M, N) : M) + (N + 63)/64*64)" + text[text.index(";", start):]


def patch_sources(raw, mode):
    if mode != MODE:
        raise ValueError(mode)
    src = modes.patch_sources(raw, BASE, pair=True)
    host = src[HOST]
    mark = "    // A sum with a residual of the same shape, read by nobody else before it is added.\n"
    host = replace_once(host, mark, share.OPEN.replace("out_is_plain(op) && ", "").replace("int(x->ne[1]), &area)", "int(x->ne[1]), mp_share_pieces(ctx, op), &area)") + mark)
    host = replace_once(host, "    if (true && ctx->use_fusion() && idx + 1 < ctx->n_nodes() && ctx->mp_private(idx, 1)", "    if (!pair && ctx->use_fusion() && idx + 1 < ctx->n_nodes() && ctx->mp_private(idx, 1)")
    host = replace_once(host, share.fill(m2.PLAN), PLAN)
    host = replace_once(host, m2.START, "ggml_metal_encoder_memory_barrier(enc);")
    host = replace_once(host, "if (pair) mp_pair_join(enc);", "")
    host = replace_once(host, "        auto pipeline = ggml_metal_library_get_pipeline_mul_mm(lib, op);\n", "        const int mp_rows = mp_share_short(ctx, op);\n        auto pipeline = ggml_metal_library_get_pipeline_mul_mm(lib, op);\n")
    host = replace_once(host, "((ne11 + nr1 - 1) / nr1), ((ne01 + nr0 - 1) / nr0), ne12 * ne13", "((ne11 + nr1 - 1) / nr1), ((mp_rows + nr0 - 1) / nr0), ne12 * ne13")
    host = replace_once(host, "static int mp_m2_encode(ggml_metal_op_t ctx, int idx) {", HOST_CODE + "static int mp_m2_encode(ggml_metal_op_t ctx, int idx) {")
    mark = "\n    if (!ctx->mp_has(ctx->mp_late, node)) mp_late_gate_plan(ctx, idx);\n"
    host = replace_once(host, mark, "\n    mp_share_settle(ctx, idx);\n    if (mp_share_fine() && mp_pair_ready()) { mp_pair_join_at(ctx->enc, 0); ggml_metal_op_concurrency_reset(ctx); }\n    mp_share_note(node->op == GGML_OP_MUL_MAT ? node->src[0]->name : ggml_op_desc(node));" + mark)
    host = replace_once(host, "static int ggml_metal_op_encode_impl(ggml_metal_op_t ctx, int idx) {\n", "static void mp_share_settle(ggml_metal_op_t ctx, int idx);\nstatic int ggml_metal_op_encode_impl(ggml_metal_op_t ctx, int idx) {\n")
    host = replace_once(room(host), "    // A sum with a residual of the same shape, read by nobody else before it is added.\n", '''    const int64_t left = pair ? w->ne[1] - area.rows : w->ne[1], padded = (x->ne[1] + 63)/64*64;
    if (ggml_backend_buft_get_alloc_size(ggml_backend_buffer_get_type(op->buffer), op) < ggml_nbytes(op) + 32 + 4*w->ne[1]*(padded - x->ne[1]) + 2*w->ne[0]*(left + padded)) return 0;
    // A sum with a residual of the same shape, read by nobody else before it is added.
''')
    src[HOST] = host
    src[m2.BUFFER] = room(src[m2.BUFFER])
    mark = "void ggml_graph_optimize(ggml_cgraph * gf) {\n"
    src[ORDER] = replace_once(src[ORDER], mark, KEEP_ORDER + mark + "    if (mp_in_pieces(gf)) return;\n")
    src[MATMUL] += share.kernels() + APART
    mark = "void mp_pair_join (ggml_metal_encoder_t encoder);\n"
    src[m2.DEVICE_H] = replace_once(src[m2.DEVICE_H], mark, mark + DECLARE + cores.DECLARE)
    code = replace_once(src[m2.DEVICE], "void mp_pair_allow(void * list) { mp_pair.list = (NSMutableArray *) list; }\n",
                        "static uint64_t mp_pair_graphs;\nvoid mp_pair_allow(void * list) { mp_pair.list = (NSMutableArray *) list; if (list) ++mp_pair_graphs; }\n")
    code = replace_once(code, "static void mp_pair_cut(ggml_metal_encoder_t encoder, bool signal) {\n", NOTES + "static void mp_pair_cut(ggml_metal_encoder_t encoder, bool signal) {\n    mp_share_watch(encoder->cmd);\n")
    code = replace_once(code, "if (!signal) [next encodeWaitForEvent", "if (!signal && mp_pair.done) [next encodeWaitForEvent")
    src[m2.DEVICE] = code + EVENTS.replace("static uint64_t mp_pair_graphs;\n", "") + cores.CODE + cores.fill(DEVICE_CODE, CORES="%d, %d" % CORES, LEAST=LEAST, SINGLE=SINGLE, FEW=FEW, SMALL=SMALL, TOKENS=TOKENS)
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
        if (int(rb + t) >= a.N) break;          // a short product has no room behind its last token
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
    int sizes[@MOST@] = {}, count = 0;
    if (mp_size) { const int size = std::max(64, std::atoi(mp_size)); if (n_tokens <= @MOST@*size) for (int left = n_tokens; left > 0; left -= size) sizes[count++] = std::min(left, size); }
    else count = mp_piece_sizes(int(n_tokens), sizes);
    auto * kv = inp_attn->mctx;
    if (std::getenv("MP_SHARE") && (!mp_halves || std::strcmp(mp_halves, "0")) && count > 1 && ubatch.n_seqs_unq == 1 && cparams.flash_attn &&
        !cparams.training && loras->empty() && inp_attn->self_attn_mask.raw && inp_attn->self_attn_mask_swa.raw &&
        inp_attn->self_attn_mask.raw->ne[1] == n_tokens && inp_attn->self_attn_mask_swa.raw->ne[1] == n_tokens &&
        !inp_attn->self_k_rot[0] && !inp_attn->self_k_rot_swa[0] && !model.layers[0].wqkv && hparams.f_clamp_kqv <= 0.0f && n_layer > 2) {
        struct piece { int64_t at, n; ggml_tensor * x, * pos, * sum, * f, * up, * gate, * down; } all[@MOST@] = {};
        const int late = count > 2 ? 2 : 1;
        const auto part = [&](ggml_tensor * t, const piece & p) {     // some rows of a matrix, or some values of a list
            return ggml_n_dims(t) < 2 ? ggml_view_1d(ctx0, t, p.n, p.at*t->nb[0]) : ggml_view_2d(ctx0, t, t->ne[0], p.n, t->nb[1], p.at*t->nb[1]);
        };
        for (int i = 0; i < count; ++i) {
            auto & p = all[i];
            p.at = i ? all[i - 1].at + all[i - 1].n : 0;
            p.n = sizes[i];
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
            const int j = i - late;         // with three pieces its first two products are done by now: hand the last one over before the attention
            if (late > 1 && j >= 0 && j < steps) middle(all[j%count], j/count);
            if (i < steps) attention(all[k], il);
            if (late < 2 && j >= 0 && j < steps) middle(all[j%count], j/count);
            if (i < steps) open(all[k], il);
        }
        inpL = join();
        ggml_build_forward_expand(gf, inpL);
    }

    for (int il = first_layer; il < n_layer; ++il) {
"""

SIZES = r"""// Pieces for a prompt of n tokens: large ones, and small ones that cost the Neural Engine less but the same however full they are.
// A rest that is too short for it goes to the GPU, or makes two small pieces with the large one before it. Returns their number, 0 for one piece.
static int mp_piece_sizes(int n, int * sizes) {
    const int large = @TOKENS@, small = @SMALL@, rest = n%large;
    if (n <= small || n > @MOST@*large) return 0;
    int count = 0;
    if (n <= 2*small || (rest >= 128 && rest <= 2*small - large)) {
        for (; n > 2*small; n -= large) sizes[count++] = large;
        sizes[count] = (n/2 + 63)/64*64;
        sizes[count + 1] = n - sizes[count];
        return count + 2;
    }
    for (; n > 0; n -= large) sizes[count++] = std::min(n, large);
    return count > 1 ? count : 0;
}
"""


def graph(text, tokens=TOKENS):
    fill = lambda part: cores.fill(part, TOKENS=tokens, SMALL=SMALL, MOST=PIECES_MOST)
    text = replace_once(text, "    for (int il = 0; il < n_layer; ++il) {\n        // expose", fill(PIECES.lstrip("\n")) + "        // expose")
    return replace_once(text, '#include "models.h"\n', '#include "models.h"\n#include "llama-kv-cache.h"\n#include "llama-kv-cache-iswa.h"\n\n#include <algorithm>\n#include <cstdlib>\n#include <cstring>\n\n' + fill(SIZES))


def header(text):
    """Room for the nodes of all pieces."""
    mark = "struct llama_model_muse_glimmer : public llama_model_base {\n"
    return replace_once(text, mark, mark + "    uint32_t graph_nodes_per_tensor() const override { return 32; }\n")


def sources():
    """The changed files of llama.cpp itself, for build_replay_prune."""
    return {GRAPH: graph, HEADER: header}


def models(folder, tool, rows=None, small=None):
    """The four Core ML models for each of the two chips, compiled for MP_SHARE. Those for the M5 are in the folder m5.
    With rows and small, only four of those sizes. tool is a folder for the program that writes them."""
    if rows is None:
        models(folder, tool, ROWS, SMALL_ROWS)
        return models(Path(folder) / "m5", tool, M5_ROWS, M5_SMALL_ROWS)
    from . import t_muse_ane
    folder, tool = Path(folder).resolve(), Path(tool).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    if t_muse_ane.main(tool, "build").returncode:
        raise SystemExit("the tool does not build")
    for tokens, name, used in (TOKENS, "", rows), (SMALL, "-small", small):
        for (columns, total), part in rows.items():
            env = {**os.environ, "MP_SHAPE": f"{columns},{part}", "MP_USE": str(used[columns, total]), "MP_TOKENS": str(tokens), "MP_KEEP": str(folder / f"{columns}x{total}{name}.mlmodelc"), "MP_RUNS": "60"}
            print(subprocess.run([tool / "t_muse_ane", tool, "pack"], env=env, check=True, text=True, capture_output=True).stdout, end="")
