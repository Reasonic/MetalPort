"""Where the time of one generated token goes on Macs without a matrix unit, and opt-in changes for it.

m2Trace: the exact build with a clock. MP_M2_TRACE=1 prints one JSON line per graph to stderr: CPU times, GPU times of every
command buffer, dispatches and barriers. MP_M2_TRACE=2 also gives every operation its own encoder with GPU timestamps. That
stops operations from overlapping, so use mode 2 for shares and mode 1 for totals. Without the variable nothing changes.

m2Decode: the exact build with changes for graphs of one token. Three of them keep every bit of the scores:
  STEP    joining, storing, convolving and activating the short history of a delta net layer is one operation instead of four
  ROWS    Q5_K products take four rows per SIMD group instead of one
  CHUNKS  three command buffers instead of one per 256 nodes, and READS copies the scores without one more buffer. CHUNKS stays on the M2 even
          with MP_M2_UNIT=1: on an M4 Max the chip then waited 3 ms for the last buffer of Qwen4 (17.3 instead of 14.3 ms), Muse did not change
The fourth, the ranked head, is on when the worker says that a request only needs the best token (mp_rank_scores), or with
MP_M2_RANK=12: a 2-bit copy of a Q6_K output head ranks all tokens, and only rows that could still win get the exact product.
The best token has its exact score. The others are estimates, so audits turn it off. That no winner is missed is a matter of
statistics, not a proof: its estimate would have to be 12 standard deviations too low. The copy takes 40% of the head's memory.
MP_M2_NO=STEP.ROWS switches parts off. All parts were measured on an M2 only and stay off on every other chip,
unless MP_M2_UNIT=1. build_modes puts lossless() into exact mode, and lossless() with rank() into fast mode. m2Rank is the ranked head alone, names with Trace add the clock.

python -m validation.gguf.build_t_m2_decode --source LLAMA --release OFFICIAL_BINARIES --backend OUT   makes a complete backend
folder with m2Decode and a worker that turns the ranked head on and off per request.
"""
import argparse
import shutil
import sys
import tempfile
from argparse import Namespace
from pathlib import Path

from metalport.gguf import build_moe, engine
from . import build_draft_gate as gate
from . import build_replay_prune
from . import build_t_decode_quick as quick
from . import build_t_decode_release as release
from . import build_t_exact_prompt as exact
from .build_moe import build_variants, replace_once
from .build_fusion_v5 import SSM
from .build_prefill import HOST
from .build_prefill_v2 import MATMUL
from .build_projection_stage import BUFFER
from .build_t_decode_head import STORE
from .build_weight_planes import OBJC
from .t_m2_rank_kernel import COUNT, KERNEL

CONTEXT, DEVICE = "ggml-metal-context.m", "ggml-metal-device.cpp"
HASHES = exact.HASHES
MODES = ("m2Trace", "m2Rank", "m2RankTrace", "m2Decode", "m2DecodeTrace")
KEEP = 12.0   # standard deviations

CLOCK = r"""
// One graph at a time, encoded by one thread. Records live until the graph is synchronized.
#include <mach/mach_time.h>
#define MP_CLOCK_BUFFERS 64
#define MP_CLOCK_OPS 512
static struct {
    int mode, buffers, dispatches, barriers;
    double begin, encoded;
    id<MTLCommandBuffer> cb[MP_CLOCK_BUFFERS];
    id<MTLCounterSampleBuffer> samples[MP_CLOCK_BUFFERS];
    int ops[MP_CLOCK_BUFFERS], count[MP_CLOCK_BUFFERS][MP_CLOCK_OPS];
    char name[MP_CLOCK_BUFFERS][MP_CLOCK_OPS][96];
} mp_clock = {-1};
static double mp_now(void) {
    static mach_timebase_info_data_t tb;
    if (!tb.denom) mach_timebase_info(&tb);
    return 1e-9*mach_absolute_time()*tb.numer/tb.denom;
}
int mp_clock_mode(void) {
    if (mp_clock.mode < 0) { const char * v = getenv("MP_M2_TRACE"); mp_clock.mode = v ? atoi(v) : 0; }
    return mp_clock.mode;
}
void mp_clock_begin(void) { if (mp_clock_mode()) { mp_clock.begin = mp_now(); mp_clock.buffers = mp_clock.dispatches = mp_clock.barriers = 0; } }
void mp_clock_encoded(void) { if (mp_clock_mode()) mp_clock.encoded = mp_now(); }
void mp_clock_done(void) {
    if (!mp_clock_mode() || !mp_clock.buffers) return;
    @autoreleasepool {
        const double done = mp_now();
        fprintf(stderr, "MPCLOCK {\"begin\":%.7f,\"encoded\":%.7f,\"done\":%.7f,\"dispatches\":%d,\"barriers\":%d,\"buffers\":[",
            mp_clock.begin, mp_clock.encoded, done, mp_clock.dispatches, mp_clock.barriers);
        for (int b = 0; b < mp_clock.buffers; ++b) {
            [mp_clock.cb[b] waitUntilCompleted];
            fprintf(stderr, "%s[%.7f,%.7f]", b ? "," : "", mp_clock.cb[b].GPUStartTime, mp_clock.cb[b].GPUEndTime);
        }
        fprintf(stderr, "],\"ops\":[");
        bool comma = false;
        for (int b = 0; b < mp_clock.buffers; ++b) if (mp_clock.samples[b]) {
            NSData * d = [mp_clock.samples[b] resolveCounterRange:NSMakeRange(0, 2*mp_clock.ops[b])];
            const MTLCounterResultTimestamp * t = d.bytes;
            for (int i = 0; d && i < mp_clock.ops[b]; ++i) {
                fprintf(stderr, "%s[%d,\"%s\",%d,%llu,%llu]", comma ? "," : "", b, mp_clock.name[b][i], mp_clock.count[b][i], t[2*i].timestamp, t[2*i + 1].timestamp);
                comma = true;
            }
            [mp_clock.samples[b] release];
            mp_clock.samples[b] = nil;
        }
        fprintf(stderr, "]}\n");
        mp_clock.buffers = 0;
    }
}
struct ggml_metal_encoder {
    id<MTLComputeCommandEncoder> obj;
    id<MTLCommandBuffer> cb;
    bool concurrent;
    int slot;
};
// Mode 2: end the encoder and start the next one with a clock at both ends.
void mp_clock_op(ggml_metal_encoder_t enc, const char * name) {
    if (mp_clock_mode() < 2 || enc->slot < 0) return;
    const int b = enc->slot, i = mp_clock.ops[b];
    if (i >= MP_CLOCK_OPS) return;
    @autoreleasepool {
        if (!mp_clock.samples[b]) {
            id<MTLDevice> dev = enc->cb.device;
            MTLCounterSampleBufferDescriptor * d = [[MTLCounterSampleBufferDescriptor new] autorelease];
            for (id<MTLCounterSet> set in dev.counterSets) if ([set.name isEqualToString:MTLCommonCounterSetTimestamp]) d.counterSet = set;
            d.storageMode = MTLStorageModeShared;
            d.sampleCount = 2*MP_CLOCK_OPS;
            NSError * error = nil;
            mp_clock.samples[b] = [dev newCounterSampleBufferWithDescriptor:d error:&error];
            if (!mp_clock.samples[b]) { fprintf(stderr, "MPCLOCK no timestamps: %s\n", error.localizedDescription.UTF8String); return; }
        }
        MTLComputePassDescriptor * pass = [MTLComputePassDescriptor computePassDescriptor];
        pass.dispatchType = enc->concurrent ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial;
        pass.sampleBufferAttachments[0].sampleBuffer = mp_clock.samples[b];
        pass.sampleBufferAttachments[0].startOfEncoderSampleIndex = 2*i;
        pass.sampleBufferAttachments[0].endOfEncoderSampleIndex = 2*i + 1;
        [enc->obj endEncoding];
        [enc->obj release];
        enc->obj = [[enc->cb computeCommandEncoderWithDescriptor:pass] retain];
        snprintf(mp_clock.name[b][i], sizeof(mp_clock.name[b][i]), "%d|%s", mp_clock.barriers, name);
        mp_clock.count[b][i] = 0;
        mp_clock.ops[b] = i + 1;
    }
}
"""


def trace(src):
    obj = replace_once(src[OBJC], "struct ggml_metal_encoder {\n    id<MTLComputeCommandEncoder> obj;\n};\n", CLOCK)
    obj = replace_once(obj, "    [res->obj retain];\n\n    return res;\n}\n\nvoid ggml_metal_encoder_free(", """    [res->obj retain];
    res->cb = cmd_buf;
    res->concurrent = concurrent;
    res->slot = -1;
    if (mp_clock_mode() && mp_clock.buffers < MP_CLOCK_BUFFERS) {
        res->slot = mp_clock.buffers++;
        mp_clock.cb[res->slot] = cmd_buf;
        mp_clock.ops[res->slot] = 0;
    }

    return res;
}

void ggml_metal_encoder_free(""")
    mark = "    [encoder->obj dispatchThreadgroups:MTLSizeMake(tg0, tg1, tg2) threadsPerThreadgroup:MTLSizeMake(tptg0, tptg1, tptg2)];\n"
    obj = replace_once(obj, mark, mark + """    if (mp_clock.mode > 0) {
        mp_clock.dispatches++;
        if (mp_clock.mode > 1 && encoder->slot >= 0 && mp_clock.ops[encoder->slot]) mp_clock.count[encoder->slot][mp_clock.ops[encoder->slot] - 1]++;
    }
""")
    mark = "void ggml_metal_encoder_memory_barrier(ggml_metal_encoder_t encoder) {\n"
    src[OBJC] = replace_once(obj, mark, mark + "    if (mp_clock.mode > 0) mp_clock.barriers++;\n")
    ctx = replace_once(src[CONTEXT], "enum ggml_status ggml_metal_graph_compute(ggml_metal_t ctx, struct ggml_cgraph * gf) {\n",
                       "void mp_clock_begin(void);\nvoid mp_clock_encoded(void);\nenum ggml_status ggml_metal_graph_compute(ggml_metal_t ctx, struct ggml_cgraph * gf) {\n    mp_clock_begin();\n")
    ctx = replace_once(ctx, "                i0 = i1;\n            }\n", "                i0 = i1;\n            }\n            mp_clock_encoded();\n")
    mark = "    // check status of all command buffers\n"
    ctx = replace_once(ctx, mark, "    mp_clock_done();\n" + mark)
    src[CONTEXT] = replace_once(ctx, "void ggml_metal_synchronize(ggml_metal_t ctx) {\n", "void mp_clock_done(void);\nvoid ggml_metal_synchronize(ggml_metal_t ctx) {\n")
    mark = "int ggml_metal_op_encode(ggml_metal_op_t ctx, int idx) {\n"
    src[HOST] = replace_once(src[HOST], mark, 'extern "C" int mp_clock_mode(void);\nextern "C" void mp_clock_op(ggml_metal_encoder_t, const char *);\n' + mark + r"""    if (mp_clock_mode() > 1) {
        const ggml_tensor * t = ctx->node(idx), * w = t->src[0];
        char name[96];
        snprintf(name, sizeof(name), "%s|%s|%s|%s", ggml_op_desc(t), w ? ggml_type_name(w->type) : "", w && w->op == GGML_OP_NONE ? w->name : "", t->name);
        mp_clock_op(ctx->enc, name);
    }
""")
    return src

RANK = r"""
extern "C" ggml_metal_buffer_id mp_head_stored(ggml_metal_buffer_t, const ggml_tensor *, ggml_metal_pipeline_with_params, size_t);
// Set by the worker for requests that only need the best token. Scores below the best are then estimates.
static std::atomic<float> mp_rank_keep{-1};
extern "C" __attribute__((visibility("default"))) void mp_rank_scores(int on) { mp_rank_keep = on ? @KEEP@f : 0.f; }
static float mp_rank_wanted() {
    float keep = mp_rank_keep;
    if (keep < 0) { const char * v = std::getenv("MP_M2_RANK"); keep = v ? std::atof(v) : 0; mp_rank_keep = keep; }
    return keep;
}
static bool mp_rank_encode(ggml_metal_op_t ctx, const ggml_tensor * op) {
    const auto * w = op->src[0], * x = op->src[1];
    const float keep = op->name[0] == 'r' ? mp_rank_wanted() : 0;
    if (keep <= 0 || std::strcmp(op->name, "result_output") || w->type != GGML_TYPE_Q6_K || x->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 ||
        !ggml_is_matrix(w) || ggml_nelements(x) != w->ne[0] || !ggml_is_contiguous(w) || !ggml_is_contiguous(x) || !ggml_is_contiguous(op) ||
        w->ne[0] % 512 || w->ne[0] > 8192 || w->ne[1] % 32 || w->ne[1] < 65536 || w->op != GGML_OP_NONE || w->view_src || !w->buffer ||
        ggml_backend_buffer_get_usage(w->buffer) != GGML_BACKEND_BUFFER_USAGE_WEIGHTS || !mp_m2_part(ctx->dev, "RANK")) return false;
    auto first = mp_late_pipeline(ctx, "kernel_mp_rank_first"), level = mp_late_pipeline(ctx, "kernel_mp_rank_floor"), second = mp_late_pipeline(ctx, "kernel_mp_rank_second");
    if (!first.pipeline || !level.pipeline || !second.pipeline || ggml_metal_pipeline_max_theads_per_threadgroup(first) < 128) return false;
    const int K = int(w->ne[0]), M = int(w->ne[1]);
    const size_t rows = GGML_PAD(size_t(M)*(K/512*41 + 1)*4, 256), best = GGML_PAD(size_t(M)/32*8, 256);
    auto copy = mp_head_stored((ggml_metal_buffer_t) w->buffer->context, w, mp_late_pipeline(ctx, "kernel_mp_rank_copy"), rows + best);
    if (!copy.metal) return false;
    auto tops = copy, floor = copy;
    tops.offs += rows; floor.offs += rows + best;
    struct { int K, M; float keep; int unused; } a = {K, M, keep, 0};
    const auto in = ggml_metal_get_buffer_id(x), out = ggml_metal_get_buffer_id(op), full = ggml_metal_get_buffer_id(w);
    auto enc = ctx->enc;
    ggml_metal_encoder_set_pipeline(enc, first);
    ggml_metal_encoder_set_bytes(enc, &a, sizeof(a), 0);
    ggml_metal_encoder_set_buffer(enc, copy, 1);
    ggml_metal_encoder_set_buffer(enc, in, 2);
    ggml_metal_encoder_set_buffer(enc, out, 3);
    ggml_metal_encoder_set_buffer(enc, tops, 4);
    ggml_metal_encoder_dispatch_threadgroups(enc, (M/32 + 3)/4, 1, 1, 32, 4, 1);
    ggml_metal_op_concurrency_reset(ctx);
    ggml_metal_encoder_set_pipeline(enc, level);
    ggml_metal_encoder_set_buffer(enc, full, 1);
    ggml_metal_encoder_set_buffer(enc, floor, 5);
    ggml_metal_encoder_dispatch_threadgroups(enc, 1, 1, 1, 32, 1, 1);
    ggml_metal_op_concurrency_reset(ctx);
    ggml_metal_encoder_set_pipeline(enc, second);
    @COUNTER@
    ggml_metal_encoder_dispatch_threadgroups(enc, (M/32 + 3)/4, 1, 1, 32, 4, 1);
    return true;
}
"""

RESIDENT = r"""
// The copy joins the residency set of the weights it was made from, so macOS treats both alike. No gain in speed was shown for this.
static void mp_head_resident(ggml_metal_buffer_t buf, id<MTLBuffer> data) {
#if defined(GGML_METAL_HAS_RESIDENCY_SETS)
    if (@available(macOS 15.0, iOS 18.0, tvOS 18.0, visionOS 2.0, *)) {
        if (!buf->rset || !buf->dev->rsets) return;
        [buf->dev->rsets->lock lock];
        [buf->rset addAllocation:data];
        [buf->rset commit];
        [buf->rset requestResidency];
        [buf->dev->rsets->lock unlock];
    }
#endif
}
"""


def part(host):
    """The switch, once and before anything that asks it."""
    return host if PART in host else replace_once(host, "struct ggml_metal_op {\n", PART + "struct ggml_metal_op {\n")


def rank(src, audit):
    """audit counts the exact rows in the word after the floor."""
    src[MATMUL] += KERNEL.replace("@COUNT@", COUNT if audit else "")
    counter = "auto count = floor; count.offs += 4; ggml_metal_encoder_set_buffer(enc, count, 6);" if audit else ""
    mark = "int ggml_metal_op_mul_mat(ggml_metal_op_t ctx, int idx) {"
    host = replace_once(part(src[HOST]), mark, RANK.replace("@KEEP@", str(KEEP)).replace("@COUNTER@", counter) + mark)
    mark = "    const int n_fuse = ggml_metal_op_mul_mat_impl(ctx, idx);"
    src[HOST] = "#include <atomic>\n" + replace_once(host, mark, "    if (mp_rank_encode(ctx, ctx->node(idx))) return 1;\n" + mark)
    mark = "struct ggml_metal_buffer {"
    obj = replace_once(src[OBJC], mark, "struct mp_head_copy;\n" + mark + "\n    struct mp_head_copy * mp_head;")
    mark = "void ggml_metal_buffer_free(ggml_metal_buffer_t buf) {\n    @autoreleasepool {"
    done = "        e->source = t->data;\n"
    store = RESIDENT + replace_once(STORE, done, "        mp_head_resident(buf, data);\n" + done)
    src[OBJC] = replace_once(obj, mark, store + mark + """
        while (buf->mp_head) {
            struct mp_head_copy * e = buf->mp_head;
            buf->mp_head = e->next;
            [e->data release];
            free(e);
        }""")
    return src


def rows(src):
    """One-row Q5_K products with four rows per SIMD group instead of one, by a kernel this backend already has for four-token checks.
    ggml reads the input four times as often. Four SIMD groups instead of two, or eight rows, are slower on the M2."""
    text = src[DEVICE]
    at = text.index("ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv(ggml_metal_library_t lib, const ggml_tensor * op")
    end = text.index("\n}\n", at)
    body = replace_once(text[at:end], "                nr0 = N_R0_Q5_K;\n", """                nr0 = N_R0_Q5_K;
                if (mp_m2_part(ggml_metal_library_get_device(lib), "ROWS") && tsrc1 == GGML_TYPE_F32 && ne11 == 1 && ne01 % 8 == 0) {
                    nsg = 2;
                    nr0 = 4;
                    suffix = "_team";
                }
""")
    src[DEVICE] = text[:at] + PART + body + text[end:]
    return src


STEP_SHADER = r"""
// One token through the recurrent convolution: join, shift the stored history, convolve, SiLU. One thread owns a channel.
kernel void kernel_mp_step_conv(constant uint & channels [[buffer(0)]], device const packed_float3 * history [[buffer(1)]], device const float * input [[buffer(2)]],
        device const packed_float4 * filter [[buffer(3)]], device packed_float3 * store [[buffer(4)]], device float * out [[buffer(5)]], uint c [[thread_position_in_grid]]) {
    if (c >= channels) return;
    const float3 h = float3(history[c]);
    const float x = input[c];
    store[c] = packed_float3(h.y, h.z, x);
    float sumf = 0.0f;
    sumf += dot(float4(h, x), float4(filter[c]));
    out[c] = sumf/(1.0f + exp(-sumf));
}
"""
STEP = r"""
// CONCAT [three old rows, new row], CPY of the last three rows to the cache, SSM_CONV, SiLU of one token. ggml runs them one after
// another, and the convolution with one thread per threadgroup. Returns the number of nodes done, or 0.
static int mp_m2_step(ggml_metal_op_t ctx, int idx) {
    if (!mp_m2_part(ctx->dev, "STEP") || !ctx->use_fusion() || idx + 3 >= ctx->n_nodes()) return 0;
    const ggml_tensor * cat = ctx->node(idx), * keep = ctx->node(idx + 1), * conv = ctx->node(idx + 2), * out = ctx->node(idx + 3);
    if (keep->op != GGML_OP_CPY || conv->op != GGML_OP_SSM_CONV || out->op != GGML_OP_UNARY || ggml_get_unary_op(out) != GGML_UNARY_OP_SILU ||
        conv->src[0] != cat || out->src[0] != conv || !ctx->mp_private(idx, 2) || !ctx->mp_private(idx + 2, 1)) return 0;
    const ggml_tensor * hist = cat->src[0], * input = cat->src[1], * filter = conv->src[1], * tail = keep->src[0];
    const int64_t C = cat->ne[1];
    if (ggml_get_op_params_i32(cat, 0) != 0 || cat->view_src || cat->ne[0] != 4 || !ggml_is_matrix(cat) || !ggml_is_contiguous(cat) || C < 64 || C > INT32_MAX ||
        hist->ne[0] != 3 || !ggml_is_contiguous(hist) || input->ne[0] != 1 || ggml_nelements(input) != C || input->nb[1] != 4 ||
        filter->ne[0] != 4 || ggml_nelements(filter) != 4*C || !ggml_is_contiguous(filter) || ggml_nelements(out) != C || !ggml_is_contiguous(out) ||
        tail->view_src != cat || tail->view_offs != 4 || tail->ne[0] != 3 || tail->ne[1] != C || tail->nb[1] != 16 || ggml_nelements(keep) != 3*C || !ggml_is_contiguous(keep)) return 0;
    for (const auto * t : {cat, hist, input, filter, tail, keep, conv, out}) if (t->type != GGML_TYPE_F32 || !t->data || uintptr_t(t->data) % 4) return 0;
    if ((out->data != input->data && !mp_apart(out, input)) || !mp_apart(out, hist) || !mp_apart(out, filter) || !mp_apart(keep, input) || !mp_apart(keep, out) ||
        (keep->data != hist->data && !mp_apart(keep, hist))) return 0;
    auto p = mp_late_pipeline(ctx, "kernel_mp_step_conv");
    if (!p.pipeline) return 0;
    for (int i = 1; i < 4; ++i) if (!ggml_metal_op_concurrency_check(ctx, ctx->node(idx + i))) { ggml_metal_op_concurrency_reset(ctx); break; }
    uint32_t channels = uint32_t(C);
    ggml_metal_encoder_set_pipeline(ctx->enc, p);
    ggml_metal_encoder_set_bytes(ctx->enc, &channels, sizeof(channels), 0);
    ggml_metal_encoder_set_buffer(ctx->enc, ggml_metal_get_buffer_id(hist), 1);
    ggml_metal_encoder_set_buffer(ctx->enc, ggml_metal_get_buffer_id(input), 2);
    ggml_metal_encoder_set_buffer(ctx->enc, ggml_metal_get_buffer_id(filter), 3);
    ggml_metal_encoder_set_buffer(ctx->enc, ggml_metal_get_buffer_id(keep), 4);
    ggml_metal_encoder_set_buffer(ctx->enc, ggml_metal_get_buffer_id(out), 5);
    ggml_metal_encoder_dispatch_threadgroups(ctx->enc, (channels + 127)/128, 1, 1, 128, 1, 1);
    return 4;
}
"""


def step(src):
    host = src[HOST]
    mark = "int ggml_metal_op_concat(ggml_metal_op_t ctx, int idx) {\n"
    src[HOST] = replace_once(part(host), mark, STEP + mark + "    if (const int done = mp_m2_step(ctx, idx)) return done;\n")
    src[SSM] += STEP_SHADER
    return src


PART = r"""// Parts of this build can be switched off to measure them: MP_M2_NO=ROWS,CHUNKS,READS,STEP,RANK
#include <cstdlib>
#include <cstring>
static bool mp_m2_part(ggml_metal_device_t dev, const char * name) {
    static const char * off = std::getenv("MP_M2_NO"), * unit = std::getenv("MP_M2_UNIT");
    const auto * props = ggml_metal_device_get_props(dev);
    if ((props->has_tensor || props->gpu_family != 8) && (!unit || std::strcmp(unit, "1"))) return false;     // measured on an M2 only
    return !off || !std::strstr(off, name);
}
"""

# Exact mode only. The system compiles the kernels, so another macOS could add in another order. MP_M2_UNIT=1 lifts this limit too.
MACOS = r"""
#include <string.h>
#include <sys/sysctl.h>
// The score bits were compared with stock's on macOS 15 only.
static bool mp_m2_macos(void) {
    static int known = -1;
    if (known < 0) {
        char version[32] = {0};
        size_t size = sizeof(version) - 1;
        known = sysctlbyname("kern.osproductversion", version, &size, NULL, 0) == 0 && strncmp(version, "15.", 3) == 0;
    }
    return known == 1;
}
"""
NOTICE = r"""
// One line for the start-up report, or nothing.
extern "C" __attribute__((visibility("default"))) const char * mp_m2_notice(void) {
    const char * unit = std::getenv("MP_M2_UNIT");
    const auto * props = ggml_metal_device_get_props((ggml_metal_device_t) ggml_backend_reg_dev_get(ggml_backend_metal_reg(), 0)->context);
    if (props->has_tensor || props->gpu_family != 8 || mp_m2_macos() || (unit && !std::strcmp(unit, "1"))) return nullptr;
    return "Exact mode runs without its M2 speedups here: their scores were checked on macOS 15 only. Fast mode keeps them.";
}
// Is a part of MP_M2_NO's list on, on this Mac and with these switches? The worker asks for Q4ROWS before it drafts in exact mode.
bool mp_m2_asked(ggml_metal_device_t dev, const char * name);
extern "C" __attribute__((visibility("default"))) int mp_m2_on(const char * name) {
    return mp_m2_asked((ggml_metal_device_t) ggml_backend_reg_dev_get(ggml_backend_metal_reg(), 0)->context, name);
}
"""
ASKED = """bool mp_m2_asked(ggml_metal_device_t dev, const char * name);
bool mp_m2_asked(ggml_metal_device_t dev, const char * name) { return mp_m2_part(dev, name); }
"""


def checked_macos(src):
    """The M2 parts stay off on every macOS version where nobody compared the score bits."""
    out = dict(src)
    for name, text in src.items():
        starts = [text.index(mark) for mark in ("static bool mp_m2_part(", "static bool mp_m2_chip(") if mark in text]
        if not starts:
            continue
        at = min(starts)
        rest = text[at:].replace("props->gpu_family != 8)", "props->gpu_family != 8 || !mp_m2_macos())").replace("(props->gpu_family == 8 ||", "((props->gpu_family == 8 && mp_m2_macos()) ||")
        out[name] = text[:at] + MACOS.lstrip() + rest
    mark = "GGML_BACKEND_DL_IMPL(ggml_backend_metal_reg)"
    out[BUFFER] = replace_once(out[BUFFER], mark, NOTICE + mark)
    mark = "int ggml_metal_op_encode(ggml_metal_op_t ctx, int idx) {\n"
    out[HOST] = replace_once(out[HOST], mark, ASKED + mark)
    return out


BUFFERS = r"""
static bool mp_m2_part(ggml_metal_device_t dev, const char * name) {
    const char * off = getenv("MP_M2_NO"), * unit = getenv("MP_M2_UNIT");
    const struct ggml_metal_device_props * props = ggml_metal_device_get_props(dev);
    if ((props->has_tensor || props->gpu_family != 8) && (!unit || strcmp(unit, "1"))) return false;
    return !off || !strstr(off, name);
}
// A graph for one token: its first product with a weight has one input row.
static bool mp_m2_single(const struct ggml_cgraph * gf) {
    for (int i = 0; i < gf->n_nodes; ++i) {
        const struct ggml_tensor * t = gf->nodes[i];
        if (t->op == GGML_OP_MUL_MAT && t->src[0]->op == GGML_OP_NONE) return ggml_nrows(t->src[1]) == 1;
    }
    return false;
}
static void mp_m2_copy(ggml_metal_t ctx) {
    for (int i = 0; i < ctx->mp_reads; ++i) memcpy(ctx->mp_read[i].to, ctx->mp_read[i].from, ctx->mp_read[i].size);
    ctx->mp_reads = 0;
}
"""


def buffers(src):
    """Three command buffers per token instead of one per 256 nodes, and plain copies of the scores instead of one more buffer."""
    ctx = replace_once(src[CONTEXT], "    bool has_error;\n};\n", """    bool has_error;

    id<MTLCommandBuffer> mp_tag;   // the last buffer of a graph for one token, only compared
    struct { const void * from; void * to; size_t size; } mp_read[4];
    int mp_reads;
};
""" + BUFFERS)
    ctx = replace_once(ctx, """        [ctx->cmd_buf_last waitUntilCompleted];
        ctx->cmd_buf_last = nil;
    }

    // check status""", """        [ctx->cmd_buf_last waitUntilCompleted];
        ctx->cmd_buf_last = nil;
        ctx->mp_tag = nil;
        mp_m2_copy(ctx);
    }

    // check status""")
    ctx = replace_once(ctx, "mp_chain_read(tensor)) return;\n    @autoreleasepool {\n", """mp_chain_read(tensor)) return;
    @autoreleasepool {
        if (ctx->mp_tag && ctx->mp_tag == ctx->cmd_buf_last && ctx->mp_reads < 4) {
            struct ggml_metal_buffer_id from = ggml_metal_get_buffer_id(tensor);
            id<MTLBuffer> buf = from.metal;
            if (buf && buf.storageMode == MTLStorageModeShared) {
                ctx->mp_read[ctx->mp_reads].from = (const char *) buf.contents + from.offs + offset;
                ctx->mp_read[ctx->mp_reads].to = data;
                ctx->mp_read[ctx->mp_reads++].size = size;
                return;
            }
        }
""")
    ctx = replace_once(ctx, "    ggml_metal_device_rsets_keep_alive(ctx->dev);\n", "    ggml_metal_device_rsets_keep_alive(ctx->dev);\n    if (ctx->mp_reads) ggml_metal_synchronize(ctx);   // the next graph may write to what still has to be read\n    ctx->mp_tag = nil;\n")
    ctx = replace_once(ctx, "            const int n_nodes_chunk = 256;\n", """            const bool single = mp_m2_single(gf);
            const bool chunks = single && ggml_metal_device_get_props(ctx->dev)->gpu_family == 8 && mp_m2_part(ctx->dev, "CHUNKS"), reads = single && mp_m2_part(ctx->dev, "READS");
""")
    ctx = replace_once(ctx, "                int i1 = i0;\n", "                const int n_nodes_chunk = chunks && i0 > 64 ? gf->n_nodes : 256;\n                int i1 = i0;\n")
    src[CONTEXT] = replace_once(ctx, """                ggml_metal_op_free(ctx_op);

                if (i1 == gf->n_nodes) mp_chain_after(cmd_buf);""", """                ggml_metal_op_free(ctx_op);

                if (reads && i1 == gf->n_nodes) ctx->mp_tag = cmd_buf;
                if (i1 == gf->n_nodes) mp_chain_after(cmd_buf);""")
    return src


def lossless(src):
    """The parts that keep every score bit, on top of an exact or a fast build."""
    return buffers(step(rows(src)))


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = {**raw, **exact.patch_sources(raw, "exactAllRelease")}
    clock = mode.endswith("Trace")
    if mode.startswith(("m2Rank", "m2Decode")):
        src = rank(src, False)
    if mode.startswith("m2Decode"):
        src = lossless(src)
    return trace(src) if clock else src


def worker_sources(source=None):
    """The release worker. With the pinned source a request that drafts does not plan its memory again (build_t_decode_quick). It asks for estimated scores when a request only uses the best token."""
    cpp, header = quick.worker_sources(Path(source).resolve()) if source else release.worker_sources()
    cpp = replace_once(cpp, "#include <unordered_map>\n", "#include <unordered_map>\n#include <dlfcn.h>\n")
    mark = '    const bool head = mode == "mtp";\n'
    start = '        send({{"protocol",2},'
    cpp = replace_once(cpp, start, """        const auto notice = reinterpret_cast<const char * (*)()>(dlsym(RTLD_DEFAULT, "mp_m2_notice"));
        const char * said = notice ? notice() : nullptr;
""" + start + '{"notice",said ? Json(said) : Json(nullptr)},')
    return replace_once(cpp, mark, mark + """    // Audits need every score. Everything else here takes the best one.
    static const auto rank_scores = reinterpret_cast<void (*)(int)>(dlsym(RTLD_DEFAULT, "mp_rank_scores"));
    if (rank_scores) rank_scores(mode == "direct" && !audit);
"""), header


def build_worker(source, base, dest):
    text, keep = worker_sources(source), gate.sources
    gate.sources = lambda _: text   # same compile and manifest steps
    try:
        gate.build(source, base, dest, "release")
    finally:
        gate.sources = keep


def build_backend(source, release_dir, out):
    """A complete backend folder: OUT/packed with this library, the usual libllama and the worker above, and OUT/stock."""
    source, release_dir, out = (Path(p).resolve() for p in (source, release_dir, out))
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        tmp = Path(tmp)
        build_moe.build(Namespace(source=source, release=release_dir, out=tmp / "metal"), ["m2Decode"], HASHES, patch_sources)
        base = tmp / "base"
        base.mkdir()
        shutil.move(tmp / "metal/m2Decode", base / "packed")
        build_replay_prune.build(source, base / "packed", tmp / "replay")
        shutil.copy2(tmp / "replay/runtime" / build_replay_prune.LIB, base / "packed" / build_replay_prune.LIB)
        engine.build_engine(source, base)
        build_worker(source, base, tmp / "done")
        shutil.copytree(release_dir, tmp / "done/stock", symlinks=True)
        shutil.move(tmp / "done", out)
    return out


if __name__ == "__main__":
    if "--backend" in sys.argv:
        parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
        for name in ("source", "release", "backend"):
            parser.add_argument("--" + name, type=Path, required=True)
        a = parser.parse_args()
        print(build_backend(a.source, a.release, a.backend))
    else:
        build_variants(MODES, HASHES, patch_sources)
