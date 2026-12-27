"""Load-time Q8_0 layout for the isolated, read-only GGUF worker."""

from .build_moe import replace_once
from .build_prefill import HOST
from .build_projection_stage import BUFFER

OBJC = "ggml-metal-device.m"
DECL = """
struct mp_weight_entry {
    const void * source;
    size_t bytes;
    id<MTLBuffer> planes;
    struct mp_weight_entry * next;
};
"""

PREPARE = r"""
// A worker loads all weights before graph submission. The index becomes
// read-only at that point and is owned by the mapped source buffer.
size_t mp_pack_immutable(ggml_metal_buffer_t buf, const struct ggml_tensor * t) {
    if (!buf->is_shared || !t->data || !ggml_metal_buffer_get_id(buf,t).metal) return 0;
    const size_t size=ggml_nbytes(t);
    const int slot=((uintptr_t)t->data>>8)%127;
    for (struct mp_weight_entry * e=buf->mp_index[slot];e;e=e->next)
        if (e->source==t->data && e->bytes==size) return 0;
    struct mp_weight_entry * e=calloc(1,sizeof(*e));
    if (!e) return 0;
    e->planes=[buf->dev->mtl_device newBufferWithLength:size options:MTLResourceStorageModeShared];
    if (!e->planes) { free(e); return 0; }
    const size_t blocks=size/34;
    const uint8_t * src=(const uint8_t *)t->data;
    uint8_t * dst=(uint8_t *)[e->planes contents];
    for (size_t i=0; i<blocks; ++i) {
        memcpy(dst+i*32,src+i*34+2,32);
        memcpy(dst+blocks*32+i*2,src+i*34,2);
    }
    e->source=t->data;
    e->bytes=size;
    e->next=buf->mp_index[slot];
    buf->mp_index[slot]=e;
    return size;
}

struct ggml_metal_buffer_id mp_lookup_immutable(ggml_metal_buffer_t buf, const struct ggml_tensor * t) {
    int slot=((uintptr_t)t->data>>8)%127;
    for (struct mp_weight_entry * e=buf->mp_index[slot];e;e=e->next)
        if (e->source==t->data && e->bytes==ggml_nbytes(t))
            return (struct ggml_metal_buffer_id){e->planes,0};
    return (struct ggml_metal_buffer_id){nil,0};
}
"""

RELEASE = """
        for (int slot=0;slot<127;++slot) {
            while (buf->mp_index[slot]) {
                struct mp_weight_entry * e=buf->mp_index[slot];
                buf->mp_index[slot]=e->next;
                [e->planes release];
                free(e);
            }
        }
"""

API = """
extern "C" size_t mp_pack_immutable(ggml_metal_buffer_t, const ggml_tensor *);
extern "C" __attribute__((visibility("default"))) size_t mp_prepare_q8(const ggml_tensor *,size_t);
size_t mp_prepare_q8(const ggml_tensor * t,size_t remaining) {
    if (!t || t->type!=GGML_TYPE_Q8_0 || t->op!=GGML_OP_NONE || t->view_src ||
        !t->buffer || !ggml_backend_buffer_is_metal(t->buffer) ||
        ggml_backend_buffer_get_usage(t->buffer)!=GGML_BACKEND_BUFFER_USAGE_WEIGHTS ||
        !ggml_is_contiguous(t) || !ggml_is_matrix(t) || t->ne[0]<128 || t->ne[0]%32 ||
        t->ne[1]<32 || t->ne[1]%2 || ggml_nbytes(t)>remaining || ggml_nbytes(t)>4*1024*1024 ||
        ggml_nbytes(t)%34) return 0;
    return mp_pack_immutable((ggml_metal_buffer_t)t->buffer->context,t);
}
"""

FETCH = """
extern "C" ggml_metal_buffer_id mp_lookup_immutable(ggml_metal_buffer_t, const ggml_tensor *);
static ggml_metal_buffer_id mp_get_planes(const ggml_tensor * t) {
    if (!t->buffer || t->view_src || t->op!=GGML_OP_NONE ||
        ggml_backend_buffer_get_usage(t->buffer)!=GGML_BACKEND_BUFFER_USAGE_WEIGHTS)
        return {nullptr,0};
    return mp_lookup_immutable((ggml_metal_buffer_t)t->buffer->context,t);
}
"""


def attach(src):
    start = "struct ggml_metal_buffer {"
    code = replace_once(
        src[OBJC], start, DECL + start + "\n    struct mp_weight_entry * mp_index[127];"
    )
    marker = (
        "void ggml_metal_buffer_free(ggml_metal_buffer_t buf) {\n    @autoreleasepool {"
    )
    src[OBJC] = replace_once(code, marker, PREPARE + marker + RELEASE)
    src[BUFFER] += "\n" + API
    marker = "int ggml_metal_op_mul_mat(ggml_metal_op_t ctx, int idx) {"
    src[HOST] = replace_once(src[HOST], marker, FETCH + marker)


DEMAND = r"""
// Only a read-only mmap worker opts into this path. Protect publication
// across parallel encoders. The cap applies across all mapped shards.
static size_t mp_live_bytes;
static NSObject * mp_panel_lock(void) {
    static NSObject * lock;
    static dispatch_once_t once;
    dispatch_once(&once, ^{ lock=[NSObject new]; });
    return lock;
}
struct ggml_metal_buffer_id mp_demand_planes(ggml_metal_buffer_t a, const struct ggml_tensor * x,
                                            ggml_metal_buffer_t b, const struct ggml_tensor * y,
                                            struct ggml_metal_buffer_id * right) {
    const struct ggml_metal_buffer_id miss={nil,0};
    if (a->owned || b->owned || !a->is_shared || !b->is_shared || a->dev!=b->dev) return miss;
    const size_t bytes=ggml_nbytes(x);
    if (!bytes || bytes%34 || bytes>4*1024*1024 || ggml_nbytes(y)!=bytes) return miss;
    @synchronized(mp_panel_lock()) {
        struct ggml_metal_buffer_id first=mp_lookup_immutable(a,x);
        *right=mp_lookup_immutable(b,y);
        const size_t demand=bytes*((first.metal==nil)+(right->metal==nil));
        if (demand && demand<=(128u<<20)-mp_live_bytes) {
            const size_t before=mp_live_bytes;
            if (!first.metal) mp_live_bytes+=mp_pack_immutable(a,x);
            if (!right->metal) mp_live_bytes+=mp_pack_immutable(b,y);
            first=mp_lookup_immutable(a,x);
            *right=mp_lookup_immutable(b,y);
            if (getenv("MP_TRACE_VERIFY")) fprintf(stderr,"MP_DEMAND %zu %zu\n",mp_live_bytes-before,mp_live_bytes);
        }
        return first;
    }
}
"""

MATCH = """
extern "C" ggml_metal_buffer_id mp_demand_planes(ggml_metal_buffer_t, const ggml_tensor *,
                                                ggml_metal_buffer_t, const ggml_tensor *, ggml_metal_buffer_id *);
static ggml_metal_buffer_id mp_active_pair(const ggml_tensor * a, const ggml_tensor * b, ggml_metal_buffer_id * right) {
    if (!std::getenv("MP_LIVE_PLANES")) return {nullptr,0};
    for (const auto * t : {a,b}) {
        if (!t->buffer || t->view_src || t->op!=GGML_OP_NONE ||
            ggml_backend_buffer_get_usage(t->buffer)!=GGML_BACKEND_BUFFER_USAGE_WEIGHTS)
            return {nullptr,0};
    }
    return mp_demand_planes((ggml_metal_buffer_t)a->buffer->context,a,
                            (ggml_metal_buffer_t)b->buffer->context,b,right);
}
"""


def attach_demand(src):
    attach(src)
    src[BUFFER] = replace_once(src[BUFFER], "\n" + API, "")
    src[HOST] = replace_once(src[HOST], FETCH, MATCH)
    eviction = RELEASE.replace(
        "[e->planes release];",
        "mp_live_bytes-=e->bytes;\n                [e->planes release];",
    )
    src[OBJC] = replace_once(src[OBJC], PREPARE, PREPARE + DEMAND)
    src[OBJC] = replace_once(
        src[OBJC],
        RELEASE,
        "\n        @synchronized(mp_panel_lock()) {" + eviction + "        }\n",
    )
