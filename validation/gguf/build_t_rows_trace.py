"""GPU timestamps around every operation of a build, without changing its folds or command buffers. Diagnostic only.

MP_ROWS=1 prints the GPU start and end of each command buffer of a graph. MP_ROWS=2 also gives each encoded operation its own
compute encoder with timestamps (stage-boundary counters) and the names of its kernels. MP_ROWS_TAG is printed on each line.
The environment is read once per graph. Encoders are chained by a fence, so operations never overlap in mode 2.
"""
import hashlib
from pathlib import Path

from . import build_t_decode_release as release
from .build_moe import build_variants, replace_once
from .build_prefill import CONTEXT, HOST

PARENT_SHA = "c80389aa0ec2"
if hashlib.sha256(Path(release.__file__).read_bytes()).hexdigest()[:12] != PARENT_SHA:
    raise ImportError("Parent builder changed: update PARENT_SHA")

DEV, DEVH, OPSH = "ggml-metal-device.m", "ggml-metal-device.h", "ggml-metal-ops.h"
HASHES = release.HASHES
MODES = tuple(m + "Rows" for m in release.MODES)

STATE = r"""
// Per-operation GPU timestamps (build_t_rows_trace.py).
#include <stdlib.h>
#include <string.h>
#define MP_ROWS_CUTS 1000
struct mp_rows_chunk { id<MTLCounterSampleBuffer> sb; int n, graph, from; char tag[64]; char * text[MP_ROWS_CUTS]; };
static id<MTLFence> mp_rows_fence;
static id<MTLCounterSet> mp_rows_set;
static struct mp_rows_chunk * mp_rows_now;   // the command buffer being encoded, one thread only
int mp_rows_mode(void) { const char * e = getenv("MP_ROWS"); return e ? atoi(e) : 0; }

"""

ENCODER = r"""struct ggml_metal_encoder {
    id<MTLComputeCommandEncoder> obj;
    id<MTLCommandBuffer> cb;
    struct mp_rows_chunk * chunk;
    int dispatches;
    char kernels[400];
};
static void mp_rows_open(struct ggml_metal_encoder * e) {
    struct mp_rows_chunk * c = e->chunk;
    MTLComputePassDescriptor * d = [MTLComputePassDescriptor computePassDescriptor];
    d.dispatchType = MTLDispatchTypeConcurrent;
    d.sampleBufferAttachments[0].sampleBuffer = c->sb;
    d.sampleBufferAttachments[0].startOfEncoderSampleIndex = 2*c->n;
    d.sampleBufferAttachments[0].endOfEncoderSampleIndex = 2*c->n + 1;
    e->obj = [[e->cb computeCommandEncoderWithDescriptor:d] retain];
    if (!e->obj) GGML_ABORT("no traced encoder");
    [e->obj waitForFence:mp_rows_fence];
    e->dispatches = 0;
    e->kernels[0] = 0;
}
void mp_rows_begin(ggml_metal_cmd_buf_t raw, int graph, int from) {
    id<MTLCommandBuffer> cb = (id<MTLCommandBuffer>) raw;
    struct mp_rows_chunk * c = calloc(1, sizeof(*c));
    c->graph = graph; c->from = from;
    const char * tag = getenv("MP_ROWS_TAG");
    snprintf(c->tag, sizeof(c->tag), "%s", tag ? tag : "-");
    if (mp_rows_mode() == 2) {
        id<MTLDevice> dev = cb.device;
        if (!mp_rows_fence) {
            mp_rows_fence = [dev newFence];
            for (id<MTLCounterSet> s in dev.counterSets) if ([s.name isEqualToString:MTLCommonCounterSetTimestamp]) mp_rows_set = [s retain];
            if (!mp_rows_set || ![dev supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary]) GGML_ABORT("no timestamps");
        }
        MTLCounterSampleBufferDescriptor * d = [[MTLCounterSampleBufferDescriptor alloc] init];
        d.counterSet = mp_rows_set; d.storageMode = MTLStorageModeShared; d.sampleCount = 2*MP_ROWS_CUTS;
        NSError * error = nil;
        c->sb = [dev newCounterSampleBufferWithDescriptor:d error:&error];
        [d release];
        if (!c->sb) GGML_ABORT("no sample buffer: %s", [[error description] UTF8String]);
        mp_rows_now = c;
    }
    [cb addCompletedHandler:^(id<MTLCommandBuffer> done) {
        @autoreleasepool {
            flockfile(stderr);
            fprintf(stderr, "MPROWCB|%s|%d|%d|%d|%.7f|%.7f\n", c->tag, c->graph, c->from, c->n, done.GPUStartTime, done.GPUEndTime);
            if (c->sb) {
                NSData * data = [c->sb resolveCounterRange:NSMakeRange(0, 2*c->n)];
                const MTLCounterResultTimestamp * t = data.bytes;
                for (int i = 0; i < c->n; ++i) {
                    fprintf(stderr, "MPROW|%s|%d|%d|%d|%llu|%llu|%s\n", c->tag, c->graph, c->from, i,
                        t ? (unsigned long long) t[2*i].timestamp : 0, t ? (unsigned long long) t[2*i+1].timestamp : 0, c->text[i]);
                    free(c->text[i]);
                }
                [c->sb release];
            }
            fflush(stderr);
            funlockfile(stderr);
            free(c);
        }
    }];
}
void mp_rows_end(void) { mp_rows_now = NULL; }
// Close the encoder of the operation just encoded and open the next one.
void mp_rows_cut(ggml_metal_encoder_t e, const char * label) {
    struct mp_rows_chunk * c = e->chunk;
    if (!c || !e->dispatches) return;
    char line[1600];
    snprintf(line, sizeof(line), "%s|%s", label, e->kernels);
    c->text[c->n] = strdup(line);
    [e->obj updateFence:mp_rows_fence];
    [e->obj endEncoding];
    [e->obj release];
    if (++c->n >= MP_ROWS_CUTS) GGML_ABORT("too many operations in one command buffer");
    mp_rows_open(e);
}
"""

NOTE = r"""
#include <string>
void mp_rows_note(ggml_metal_op_t ctx, int idx, int res) {
    std::string s = ggml_get_name(ctx->node(idx));
    for (char & ch : s) if (ch == '|') ch = '/';
    s += "|";
    for (int j = 0; j < res; ++j) { if (j) s += "+"; s += ggml_op_desc(ctx->node(idx + j)); }
    const ggml_tensor * t = ctx->node(idx);
    auto dims = [&](const ggml_tensor * x) {
        char b[160];
        snprintf(b, sizeof(b), "%s:%lldx%lldx%lldx%lld", ggml_type_name(x->type), (long long) x->ne[0], (long long) x->ne[1], (long long) x->ne[2], (long long) x->ne[3]);
        s += b;
    };
    s += "|"; dims(t);
    for (int j = 0; j < 4; ++j) if (t->src[j]) { s += "/"; dims(t->src[j]); }
    mp_rows_cut(ctx->enc, s.c_str());
}
"""


def apply(src):
    dev = src[DEV]
    dev = replace_once(dev, "struct ggml_metal_pipeline {\n    id<MTLComputePipelineState> obj;\n", "struct ggml_metal_pipeline {\n    id<MTLComputePipelineState> obj;\n    char * mp_name;\n")
    dev = replace_once(dev, "        res.pipeline->obj = obj;\n", "        res.pipeline->obj = obj;\n        res.pipeline->mp_name = strdup(name);\n")
    dev = replace_once(dev, "struct ggml_metal_encoder {\n    id<MTLComputeCommandEncoder> obj;\n};\n", STATE + ENCODER)
    dev = replace_once(dev, "    id<MTLCommandBuffer> cmd_buf = (id<MTLCommandBuffer>) cmd_buf_raw;\n\n    if (concurrent) {\n",
                       "    id<MTLCommandBuffer> cmd_buf = (id<MTLCommandBuffer>) cmd_buf_raw;\n\n    if (mp_rows_now) { res->cb = cmd_buf; res->chunk = mp_rows_now; mp_rows_open(res); return res; }\n\n    if (concurrent) {\n")
    dev = replace_once(dev, "    [encoder->obj setComputePipelineState:pipeline.pipeline->obj];\n",
                       "    [encoder->obj setComputePipelineState:pipeline.pipeline->obj];\n"
                       "    if (encoder->chunk) { size_t n = strlen(encoder->kernels); snprintf(encoder->kernels + n, sizeof(encoder->kernels) - n, \"%s%s\", n ? \"+\" : \"\", pipeline.pipeline->mp_name); }\n")
    dev = replace_once(dev, "    [encoder->obj dispatchThreadgroups:", "    encoder->dispatches++;\n    [encoder->obj dispatchThreadgroups:")
    # Weight preparation dispatches on a queue of its own, once. Nothing else may bypass the wrapper.
    if dev.count("[encoder->obj dispatch") != 1:
        raise ValueError("another way to dispatch")
    # The last encoder of a command buffer may hold nothing; its fence still has to pass.
    dev = replace_once(dev, "void ggml_metal_encoder_end_encoding(ggml_metal_encoder_t encoder) {\n    [encoder->obj endEncoding];\n",
                       "void ggml_metal_encoder_end_encoding(ggml_metal_encoder_t encoder) {\n    if (encoder->chunk) [encoder->obj updateFence:mp_rows_fence];\n    [encoder->obj endEncoding];\n")
    src[DEV] = dev
    decl = "int ggml_metal_op_encode(ggml_metal_op_t ctx, int idx);\n"
    src[OPSH] = replace_once(src[OPSH], decl, decl + "void mp_rows_note(ggml_metal_op_t ctx, int idx, int res);\nint mp_rows_mode(void);\n"
                             "void mp_rows_begin(ggml_metal_cmd_buf_t cb, int graph, int from);\nvoid mp_rows_end(void);\nvoid mp_rows_cut(ggml_metal_encoder_t e, const char * label);\n")
    mark = "int ggml_metal_op_concat(ggml_metal_op_t ctx, int idx) {"
    src[HOST] = replace_once(src[HOST], mark, NOTE + "\n" + mark)
    c = src[CONTEXT]
    c = replace_once(c, "            const int n_nodes_chunk = 256;\n", "            const int n_nodes_chunk = 256;\n            static int mp_rows_graph = 0;\n            const int mp_rows = mp_rows_mode();\n            if (mp_rows) ++mp_rows_graph;\n")
    c = replace_once(c, "                ggml_metal_op_t ctx_op = ggml_metal_op_init(ctx->dev, cmd_buf, gf, ctx->finfo, i0, i1,\n",
                     "                if (mp_rows) mp_rows_begin(cmd_buf, mp_rows_graph, i0);\n                ggml_metal_op_t ctx_op = ggml_metal_op_init(ctx->dev, cmd_buf, gf, ctx->finfo, i0, i1,\n")
    c = replace_once(c, "                    const int res = ggml_metal_op_encode(ctx_op, idx);\n                    if (res == 0) {",
                     "                    const int res = ggml_metal_op_encode(ctx_op, idx);\n                    if (mp_rows == 2) mp_rows_note(ctx_op, idx, res);\n                    if (res == 0) {")
    c = replace_once(c, "                ggml_metal_op_free(ctx_op);\n\n                if (i1 == gf->n_nodes)", "                ggml_metal_op_free(ctx_op);\n                mp_rows_end();\n\n                if (i1 == gf->n_nodes)")
    src[CONTEXT] = c
    return src


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    return apply(release.patch_sources(raw, mode.removesuffix("Rows")))


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
