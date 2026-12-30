"""museShare: Muse's feed-forward products on the GPU and the Neural Engine together, for Macs without a GPU matrix unit. NOT bit-exact.

A trial build on top of fast mode. It changes the hand-over of m2Pair (build_t_m2_prompt), which gives the last rows of large products
to the CPU: here they go to the Neural Engine, through Apple's public Core ML. The numbers are those of t_muse_layer_m4:
  GPU            its rows with the half products of exact mode
  Neural Engine  its rows as INT8 x INT8, one scale for a token and for a row. The GPU rounds the inputs, unpacks these weights from
                 Q4_K, calculates the up to 64 or 128 columns with very large inputs apart, and scales and adds the parts
Only Q4_K products of 6,656 x 19,968 and 19,968 x 6,656 with nearly as many tokens as the Core ML model has. Everything else is fast mode.
It needs macOS 26, MP_M2_UNIT=1 on an M4 and MP_SHARE=FOLDER with the models that models() writes: they hold no weights.
Without the folder, or if Core ML plans a product for the CPU, nothing changes. MP_SHARE_CPU=1 calculates the same sums on the CPU, for
tests. If a prediction fails, the CPU does that product and the Neural Engine gets no more work. MP_SHARE_TRACE=1 prints each product.
"""
import os
from pathlib import Path
import subprocess

from . import build_modes as modes
from . import build_t_m2_prompt as m2
from . import t_muse_layer_m4 as layer
from .build_moe import replace_once
from .build_prefill import HOST
from .build_prefill_v2 import MATMUL

MODE, BASE, TOKENS = "museShare", "fastTileChain", 2048
HASHES = modes.hashes(BASE)
ROWS = {(6656, 19968): 12544, (19968, 6656): 4160}      # columns and rows of a product: the rows of the Neural Engine, fastest of three on an M4 Max

DECLARE = """
// The Neural Engine's part of one kind of product. at: places of large, steps, sizes, classes, bits, list and scales in own.
struct mp_share_area { void * codes, * weights, * sums, * own; int index, tokens, rows; size_t at[7]; };
bool mp_share_open(ggml_metal_encoder_t encoder, int columns, int rows, int tokens, struct mp_share_area * area);
void mp_share_run (const void * index);
"""
DEVICE_CODE = r"""
#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include <unistd.h>
__asm__(".linker_option \"-framework\", \"CoreML\"");
__asm__(".linker_option \"-framework\", \"CoreVideo\"");
__asm__(".linker_option \"-framework\", \"Accelerate\"");
static struct mp_share_side { int columns; bool tried, ready, cpu; struct mp_share_area area; MLModel * model; id<MLFeatureProvider> in; MLPredictionOptions * to; CVPixelBufferRef result; void * base[3]; } mp_share_sides[2];
static bool mp_share_off = false;

// Memory that the GPU and the Neural Engine use without a copy. It stays locked, so its address does not change.
static MLMultiArray * mp_share_surface(id<MTLDevice> device, int lines, int values, bool bytes, void ** buffer, void ** base) {
    CVPixelBufferRef p = NULL;
    NSDictionary * how = @{(id) kCVPixelBufferIOSurfacePropertiesKey: @{}, (id) kCVPixelBufferMetalCompatibilityKey: @YES};
    if (CVPixelBufferCreate(NULL, values, lines, bytes ? kCVPixelFormatType_OneComponent8 : kCVPixelFormatType_OneComponent16Half, (CFDictionaryRef) how, &p)) return nil;
    CVPixelBufferLockBaseAddress(p, 0);
    const size_t line = CVPixelBufferGetBytesPerRow(p), page = (size_t) sysconf(_SC_PAGESIZE);
    if (line != (size_t) values*(bytes ? 1 : 2)) return nil;
    *base = CVPixelBufferGetBaseAddress(p);
    *buffer = [device newBufferWithBytesNoCopy:*base length:(line*lines + page - 1)/page*page options:MTLResourceStorageModeShared deallocator:nil];
    return *buffer ? [[MLMultiArray alloc] initWithPixelBuffer:p shape:@[@(lines), @(values)]] : nil;
}

static bool mp_share_load(struct mp_share_side * s, id<MTLDevice> device, int columns, int rows, const char * folder) {
    if (@available(macOS 26, *)) {
        NSError * error = nil;
        NSURL * path = [NSURL fileURLWithPath:[NSString stringWithFormat:@"%s/%dx%d.mlmodelc", folder, columns, rows]];
        MLModelConfiguration * c = [[MLModelConfiguration new] autorelease];
        c.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
        s->model = [[MLModel modelWithContentsOfURL:path configuration:c error:&error] retain];
        if (!s->model) return false;
        s->cpu = getenv("MP_SHARE_CPU") != NULL;
        dispatch_semaphore_t done = dispatch_semaphore_create(0);
        __block int elsewhere = 0, here = 0;
        [MLComputePlan loadContentsOfURL:path configuration:c completionHandler:^(MLComputePlan * plan, NSError * bad) {
            (void) bad;
            for (MLModelStructureProgramOperation * o in plan.modelStructure.program.functions[@"main"].block.operations) {
                MLComputePlanDeviceUsage * u = [plan computeDeviceUsageForMLProgramOperation:o];
                if (u) { if ([(id) u.preferredComputeDevice isKindOfClass:[MLNeuralEngineComputeDevice class]]) ++here; else ++elsewhere; }
            }
            dispatch_semaphore_signal(done);
        }];
        const bool late = dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 30*NSEC_PER_SEC)) != 0;
        if (!s->cpu && (late || elsewhere || !here)) return false;
        NSArray<NSNumber *> * w = s->model.modelDescription.inputDescriptionsByName[@"w"].multiArrayConstraint.shape, * x = s->model.modelDescription.inputDescriptionsByName[@"x"].multiArrayConstraint.shape;
        struct mp_share_area * a = &s->area;
        a->rows = w[0].intValue; a->tokens = x[0].intValue;
        MLMultiArray * xs = mp_share_surface(device, a->tokens, columns, true, &a->codes, &s->base[0]), * ws = mp_share_surface(device, a->rows, columns, true, &a->weights, &s->base[1]),
                     * ys = mp_share_surface(device, a->tokens, a->rows, false, &a->sums, &s->base[2]);
        if (!xs || !ws || !ys) return false;
        s->in = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"x": xs, @"w": ws} error:&error];
        s->to = [MLPredictionOptions new]; s->to.outputBackings = @{@"y": ys}; s->result = ys.pixelBuffer;
        const size_t tiles = (a->tokens + 127)/128, most = columns > 8192 ? 128 : 64;
        const size_t sizes[7] = {a->tokens*most*2, (size_t) a->tokens*8, (size_t) a->tokens*4, tiles*columns*2, tiles*columns/8, tiles*most*4, (size_t) a->rows*4};
        size_t total = 0;
        for (int i = 0; i < 7; ++i) { a->at[i] = total; total += (sizes[i] + 255)/256*256; }
        a->own = [device newBufferWithLength:total options:MTLResourceStorageModePrivate];
        return a->own && s->in;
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
        s->area.index = index;
        if (!s->ready) fprintf(stderr, "MetalPort: no Neural Engine for products of %d columns, the GPU does them\n", columns);
    }
    // A model has a fixed number of tokens, so its time does not shrink with a shorter prompt.
    if (!s->ready || s->area.rows >= rows || tokens > s->area.tokens || tokens*10 < s->area.tokens*6) return false;
    *area = s->area;
    return true;
}

// The same whole sums on the CPU, times 2^-15.
static void mp_share_plain(struct mp_share_side * s) {
    const int K = s->columns, M = s->area.rows, N = s->area.tokens, R = 128;
    const int8_t * x = s->base[0], * w = s->base[1];
    __fp16 * y = s->base[2];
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
    struct mp_share_side * s = &mp_share_sides[*(const int *) raw];
    static int trace = -1;
    if (trace < 0) trace = getenv("MP_SHARE_TRACE") != NULL;
    const double from = clock_gettime_nsec_np(CLOCK_UPTIME_RAW)*1e-6;
    bool good = false;
    if (!s->cpu && !mp_share_off) @autoreleasepool {
        NSError * error = nil;
        id<MLFeatureProvider> r = [s->model predictionFromFeatures:s->in options:s->to error:&error];
        good = r && [r featureValueForName:@"y"].multiArrayValue.pixelBuffer == s->result;
        if (!good) { mp_share_off = true; fprintf(stderr, "MetalPort: the Neural Engine failed, prompts stay on the GPU\n"); }
    }
    if (!good) mp_share_plain(s);
    if (trace) fprintf(stderr, "MPTRACE SHARE %d %d %d %s %.3f %.3f\n", s->columns, s->area.rows, s->area.tokens, good ? "NE" : "CPU", from, clock_gettime_nsec_np(CLOCK_UPTIME_RAW)*1e-6);
}
"""
HOST_CODE = r"""
struct mp_share_steps {
    ggml_metal_op_t ctx; ggml_metal_buffer_id w, x, dst; mp_share_area a; int K, N, pitch, first;     // first: the rows of the GPU come before
    ggml_metal_buffer_id own(int i) const { return {a.own, a.at[i]}; }
    int most() const { return K > 8192 ? 128 : 64; }
    ggml_metal_buffer_id rows() const { auto r = w; r.offs += size_t(first)*(K/256)*144; return r; }
    void run(const char * name, int M, std::initializer_list<ggml_metal_buffer_id> b, int g0, int g1, int threads, int memory = 0) const {
        auto enc = ctx->enc;
        int dims[4] = {K, M, N, most()}, i = 1;
        ggml_metal_encoder_set_pipeline(enc, mp_late_pipeline(ctx, name));
        ggml_metal_encoder_set_bytes(enc, dims, sizeof(dims), 0);
        for (const auto & v : b) ggml_metal_encoder_set_buffer(enc, v, i++);
        if (memory) ggml_metal_encoder_set_threadgroup_memory_size(enc, memory, 0);
        ggml_metal_encoder_dispatch_threadgroups(enc, g0, g1, 1, threads, 1, 1);
    }
    void prepare() const {
        const bool all = K <= 8192;
        const int tiles = (N + 127)/128;
        const auto next = [&] { ggml_metal_encoder_memory_barrier(ctx->enc); };
        next();
        run("kernel_mp_apart_sizes", 0, {x, own(2)}, N, 1, 32);
        run("kernel_mp_flat_rows_1", a.rows, {rows(), own(6)}, a.rows/64, 1, 64);
        next();
        run("kernel_mp_apart_peaks", 0, {x, own(2), own(3)}, K/256, tiles, 32);
        run("kernel_mp_share_unpack", a.rows, {rows(), own(6), {a.weights, 0}}, a.rows, 1, 32);
        next();
        if (all) { run("kernel_mp_apart_join", 0, {own(3)}, K/256, 1, 32); next(); }
        run("kernel_mp_apart_pick", 0, {own(3), own(4), own(5)}, all ? 1 : tiles, 1, 32, 2048);
        next();
        run(all ? "kernel_mp_apart_inputs_all" : "kernel_mp_apart_inputs", 0, {x, own(4), own(5), {a.codes, 0}, own(0), own(1)}, N, 1, 32);
    }
    void finish() const {
        auto to = dst;
        to.offs += size_t(first)*4;
        int more[2] = {pitch, K > 8192};
        ggml_metal_encoder_set_bytes(ctx->enc, more, sizeof(more), 8);
        ggml_metal_encoder_set_threadgroup_memory_size(ctx->enc, 64*32*4, 1);
        run("kernel_mp_split_add", a.rows, {rows(), own(0), own(1), own(5), own(6), {a.sums, 0}, to}, (N + 63)/64, a.rows/32, 32, 32*128*2);
    }
};
"""
OPEN = """    // Rows for the Neural Engine. Its results come as sums, so a residual is added later.
    mp_share_area area = {};
    const bool pair = w->type == GGML_TYPE_Q4_K && out_is_plain(op) && mp_pair_ready() && mp_share_open(ctx->enc, int(w->ne[0]), int(w->ne[1]), int(x->ne[1]), &area);
"""
PLAN = """mp_share_steps share = { ctx, ggml_metal_get_buffer_id(w), ggml_metal_get_buffer_id(x), ggml_metal_get_buffer_id(op), area, args.K, args.N, args.pitch, args.M - area.rows };
    if (pair) {
        args.M -= area.rows;
        share.prepare();
        mp_pair_start(enc, mp_share_run, &area.index, sizeof(int));
    }"""


def kernels():
    text = layer.kernels()
    text = text[:text.index(m2.SHADER.split("@", 1)[0])]        # fast mode has the M2 kernels already
    return "#ifndef GGML_METAL_HAS_TENSOR\n" + text.replace("mp_int8_args", "mp_share_args") + "#endif\n"


def fill(text):
    for key, value in {"SHARE": m2.SHARE, "WORK": m2.WORK}.items():
        text = text.replace(f"@{key}@", str(value))
    return text


def patch_sources(raw, mode):
    if mode != MODE:
        raise ValueError(mode)
    src = modes.patch_sources(raw, BASE, pair=True)
    host = src[HOST]
    mark = "    // A sum with a residual of the same shape, read by nobody else before it is added.\n"
    host = replace_once(host, mark, OPEN.replace("out_is_plain(op) && ", "") + mark)
    host = replace_once(host, "    if (true && ctx->use_fusion() && idx + 1 < ctx->n_nodes() && ctx->mp_private(idx, 1)", "    if (!pair && ctx->use_fusion() && idx + 1 < ctx->n_nodes() && ctx->mp_private(idx, 1)")
    host = replace_once(host, fill(m2.PLAN), PLAN)
    host = replace_once(host, m2.START, "ggml_metal_encoder_memory_barrier(enc);")
    host = replace_once(host, "if (pair) mp_pair_join(enc);", "if (pair) { mp_pair_join(enc); share.finish(); }")
    host = replace_once(host, "static int mp_m2_encode(ggml_metal_op_t ctx, int idx) {", HOST_CODE + "static int mp_m2_encode(ggml_metal_op_t ctx, int idx) {")
    src[HOST] = host
    src[MATMUL] += kernels()
    mark = "void mp_pair_join (ggml_metal_encoder_t encoder);\n"
    src[m2.DEVICE_H] = replace_once(src[m2.DEVICE_H], mark, mark + DECLARE)
    src[m2.DEVICE] = src[m2.DEVICE] + DEVICE_CODE
    return src


def models(folder, tool):
    """The two Core ML models, compiled for MP_SHARE. tool is a folder for the program that writes them."""
    from . import t_muse_ane
    folder, tool = Path(folder).resolve(), Path(tool).resolve()
    folder.mkdir(parents=True, exist_ok=True)
    if t_muse_ane.main(tool, "build").returncode:
        raise SystemExit("the tool does not build")
    for (columns, rows), share in ROWS.items():
        env = {**os.environ, "MP_SHAPE": f"{columns},{share}", "MP_TOKENS": str(TOKENS), "MP_KEEP": str(folder / f"{columns}x{rows}.mlmodelc")}
        print(subprocess.run([tool / "t_muse_ane", tool, "pack"], env=env, check=True, text=True, capture_output=True).stdout, end="")
