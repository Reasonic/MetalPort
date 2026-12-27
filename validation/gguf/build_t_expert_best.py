"""Optional, NOT bit-exact: INT8 experts on top of prompt's best stack.

expertBest: bestPrompt with INT8 experts (build_t_expert_int8).
expertBestHalf: the same, and the expert outputs that only the weighted sum reads are stored
as half (build_t_expert_half).
Never compare with score hashes or mix timings with exact results.

It also repairs the stored INT8 copies of the dense weights, which come from build_int8_prompt:
a write to a weight buffer marks its copies, and the next use rounds the new weights again.
A copy is made only while all copies of that weight buffer stay under a quarter of its size and
the device stays under 90% of its recommended working set. Otherwise the weights are
rounded for every batch, as in int8Dense. Audit modes print each copy's allocated bytes.
"""
from . import build_t_expert_half as half
from . import build_t_expert_int8 as int8
from . import build_t_prompt_best as best
from .build_moe import build_variants, replace_once
from .build_weight_planes import OBJC

BASES = {"expertBest": ("bestPrompt", int8), "expertBestHalf": ("bestPrompt", half)}
MODES = tuple(m + a for m in BASES for a in ("", "Audit"))
HASHES = {**best.HASHES, **int8.HASHES}

FIND = """        for (struct mp_int8_copy * e = buf->mp_int8; e; e = e->next)
            if (e->source == t->data && e->bytes == ggml_nbytes(t)) return (struct ggml_metal_buffer_id){e->data, 0};
"""
FIND_NEW = """        size_t held = 0;
        struct mp_int8_copy * old = NULL;
        for (struct mp_int8_copy * e = buf->mp_int8; e; e = e->next) {
            held += e->data.allocatedSize;
            if (e->source == t->data && e->bytes == ggml_nbytes(t)) old = e;
        }
        if (old && !old->stale) return (struct ggml_metal_buffer_id){old->data, 0};
"""
MAKE = """        id<MTLBuffer> data = [buf->dev->mtl_device newBufferWithLength:scales + dims[1]*sizeof(float) options:MTLResourceStorageModePrivate];
        struct mp_int8_copy * e = data ? calloc(1, sizeof(*e)) : NULL;
        if (!e) { [data release]; return miss; }
"""
MAKE_NEW = """        const size_t need = scales + dims[1]*sizeof(float);
        id<MTLDevice> device = buf->dev->mtl_device;
        if (!old && (held + need > buf->all_size/4 ||
            device.currentAllocatedSize + need > device.recommendedMaxWorkingSetSize/10*9)) return miss;
        id<MTLBuffer> data = old ? old->data : [device newBufferWithLength:need options:MTLResourceStorageModePrivate];
        struct mp_int8_copy * e = old ? old : data ? calloc(1, sizeof(*e)) : NULL;
        if (!e) { [data release]; return miss; }
"""
FAIL = "            if (cb.status != MTLCommandBufferStatusCompleted) { [data release]; free(e); return miss; }\n"
FAIL_NEW = "            if (cb.status != MTLCommandBufferStatusCompleted) { if (!old) { [data release]; free(e); } return miss; }\n"
KEEP = """        e->next = buf->mp_int8;
        buf->mp_int8 = e;
"""
KEEP_NEW = """        e->stale = false;
        if (!old) {
            e->next = buf->mp_int8;
            buf->mp_int8 = e;
        }
"""
SCALES_DONE = "        return e->stale ? miss : (struct ggml_metal_buffer_id){e->data, 0};\n"


def repair(obj, audit):
    """Fix the stored dense copies. The expert patches must already be in place: their write hooks are reused."""
    obj = replace_once(obj, "struct mp_int8_copy { const void * source; size_t bytes; id<MTLBuffer> data;",
                       "struct mp_int8_copy { const void * source; size_t bytes; bool stale; id<MTLBuffer> data;")
    trace = lambda kind: f'        fprintf(stderr, "MPTRACE COPY {kind} %zu\\n", (size_t) e->data.allocatedSize);\n' if audit else ""
    for old, new in ((FIND, FIND_NEW), (MAKE, MAKE_NEW), (FAIL, FAIL_NEW), (KEEP, KEEP_NEW + trace("dense")),
                     (SCALES_DONE, trace("scales") + SCALES_DONE)):
        obj = replace_once(obj, old, new)
    # Both lists use one lock from here on, since every write hook visits both.
    own = """    static NSObject * lock;
    static dispatch_once_t once;
    dispatch_once(&once, ^{ lock = [NSObject new]; });
    const struct ggml_metal_buffer_id miss = {nil, 0};
    @synchronized(lock) {"""
    obj = replace_once(obj, own, "    const struct ggml_metal_buffer_id miss = {nil, 0};\n    @synchronized(mp_x8_lock()) {")
    obj = replace_once(obj, "struct mp_int8_copy { const void", "static NSObject * mp_x8_lock(void);\nstruct mp_int8_copy { const void")
    obj = replace_once(obj, "for (struct mp_x8_scales * e = buf->mp_x8; e; e = e->next) e->stale = true; }",
                       "for (struct mp_x8_scales * e = buf->mp_x8; e; e = e->next) e->stale = true;\n"
                       "        for (struct mp_int8_copy * e = buf->mp_int8; e; e = e->next) e->stale = true; }")
    for buf in ("buf", "buf_dst"):
        obj = obj.replace(f"    if ({buf}->mp_x8) mp_x8_written({buf});\n", f"    if ({buf}->mp_x8 || {buf}->mp_int8) mp_x8_written({buf});\n")
    return obj


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    audit = mode.endswith("Audit")
    base, experts = BASES[mode.removesuffix("Audit")]
    src = {**raw, **best.patch_sources({k: raw[k] for k in best.HASHES}, base + ("Audit" if audit else ""))}
    src = experts.apply(src, audit)
    src[OBJC] = repair(src[OBJC], audit)
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
# parts 357fc7e68697
