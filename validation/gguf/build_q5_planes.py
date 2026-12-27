"""Lossless Q5_K verification layouts in an isolated immutable GGUF worker."""

from . import build_weight_planes as planes, build_q5_lanes as lanes
from .build_shared_projection import HASHES
from .build_moe import replace_once, build_variants
from .build_prefill import HOST
from .build_decode_rows import MV

LAYOUTS = (8, 16, 32, 64, 128)
SCHEDULES = ("reorder2", "reorder4", "eight", "quad1", "quad2", "quad4")
MODES = (
    "control",
    *(f"split{span}_{schedule}" for span in LAYOUTS for schedule in SCHEDULES),
)

# Keep the 16-byte header intact. Group high bits and each code half
# separately to let neighboring lanes read adjacent data.
PACK = """
    for (size_t i=0; i<blocks; ++i) {
        const uint8_t * block=src+176*i;
        memcpy(dst+16*i,block,16);
        memcpy(dst+16*blocks+32*i,block+16,32);
        for (size_t j=0;j<128;j+=@SPAN@)
            memcpy(dst+(48+j)*blocks+i*@SPAN@,block+48+j,@SPAN@);
    }
"""
LOOKUP = r"""
extern "C" ggml_metal_buffer_id mp_demand_planes(ggml_metal_buffer_t, const ggml_tensor *,
                                                ggml_metal_buffer_t, const ggml_tensor *, ggml_metal_buffer_id *);
static ggml_metal_buffer_id mp_q5_cache(const ggml_tensor * t) {
    if (!std::getenv("MP_LIVE_PLANES") || !t->buffer || t->view_src || t->op!=GGML_OP_NONE ||
        ggml_backend_buffer_get_usage(t->buffer)!=GGML_BACKEND_BUFFER_USAGE_WEIGHTS)
        return {nullptr,0};
    ggml_metal_buffer_id right={nullptr,0};
    auto buf=(ggml_metal_buffer_t)t->buffer->context;
    return mp_demand_planes(buf,t,buf,t,&right);
}
"""
LAUNCH = r"""
    auto weights=ggml_metal_get_buffer_id(op->src[0]);
    if (ctx->mp_verify_width==ne11 && (ne11==4 || ne11==8) && nr1==@COLS@ &&
        nr0==@ROWS@ && nsg==2 && op->src[0]->type==GGML_TYPE_Q5_K &&
        op->src[1]->type==GGML_TYPE_F32 && ggml_is_matrix(op->src[0]) &&
        ggml_is_matrix(op->src[1]) && ggml_is_contiguous(op->src[0]) &&
        ggml_is_contiguous(op) && ne00>=1024 && ne00%256==0 &&
        ne01>=1024 && ne01%(@ROWS@*2)==0) {
        auto packed=mp_q5_cache(op->src[0]);
        if (packed.metal) {
            weights=packed;
            args.mp_draft_rows=-1;
        }
    }
"""
CODE = """
            if (args.mp_draft_rows == -1) {
                const ulong blocks=ulong(args.ne01)*nb;
                const ulong id=ulong(first_row+row)*nb+i;
                device const uint8_t * base=(device const uint8_t *)src0;
                dh=(device const half *)(base+16*id);
                a=(device const uint16_t *)(base+16*id+4)+iq;
                qh=base+16*blocks+32*id+l0;
                q1=base+(48+(q_offset/@SPAN@)*@SPAN@)*blocks+id*@SPAN@+q_offset%@SPAN@;
                q2=base+(48+((q_offset+64)/@SPAN@)*@SPAN@)*blocks+id*@SPAN@+(q_offset+64)%@SPAN@;
            }
"""


def patch_sources(raw, mode):
    from .build_engine import shared_sources

    if mode == "reorder4":
        return lanes.patch_sources(raw, mode)
    if mode not in MODES:
        raise ValueError(mode)
    s = shared_sources(raw, "q5four")
    if mode == "control":
        return s
    span, schedule = mode[5:].split("_")
    lanes.apply(s, schedule)
    rows = 8 if schedule == "eight" else int(schedule[-1])
    cols = 4 if schedule.startswith("quad") else 2
    planes.attach_demand(s)
    obj = s[planes.OBJC]
    i = obj.index(
        "    for (size_t i=0; i<blocks; ++i) {", obj.index("size_t mp_pack_immutable(")
    )
    j = obj.index("    e->source=t->data;", i)
    obj = obj[:i] + PACK.replace("@SPAN@", span) + obj[j:]
    obj = replace_once(obj, "blocks=size/34", "blocks=size/176")
    obj = replace_once(
        obj, "bytes%34 || bytes>4*1024*1024", "bytes%176 || bytes>64*1024*1024"
    )
    obj = replace_once(
        obj,
        "a->owned || b->owned ||",
        '((a->owned || b->owned) && !getenv("MP_SYNTHETIC_Q5")) ||',
    )
    obj = replace_once(
        obj,
        "bytes*((first.metal==nil)+(right->metal==nil))",
        "bytes*(first.metal==nil)",
    )
    obj = replace_once(
        obj, "if (!right->metal) mp_live_bytes+=mp_pack_immutable(b,y);", ""
    )
    s[planes.OBJC] = replace_once(obj, "128u<<20", "768u<<20")
    h = replace_once(s[HOST], planes.MATCH, "")
    i = h.index("static int ggml_metal_op_mul_mat_mv(")
    j = h.index("\n}", i)
    body = h[i:j]
    body = replace_once(
        body,
        "const int limit = args.mp_draft_rows;",
        "const int limit = args.mp_draft_rows > 0 ? args.mp_draft_rows : 0;",
    )
    body = replace_once(body, "ggml_metal_get_buffer_id(op->src[0])", "weights")
    mark = "    ggml_metal_encoder_set_pipeline(enc, pipeline);"
    body = replace_once(
        body,
        mark,
        LAUNCH.replace("@ROWS@", str(rows)).replace("@COLS@", str(cols)) + mark,
    )
    s[HOST] = h[:i] + LOOKUP + body + h[j:]
    shader = s[MV]
    i = shader.index("void kernel_mul_mv_q5_K_f32_reuse_impl(")
    j = shader.index("\n}", i)
    body = shader[i:j]
    start = body.index("        device const uint8_t * q1 =")
    end = body.index("        device const float * y2", start)
    original = body[start:end].replace("x[i]", "x[i+row*nb]")
    mark = "            device const uint8_t * q2 = q1 + 64;"
    body = replace_once(
        body[:start] + body[end:], mark, original + mark + CODE.replace("@SPAN@", span)
    )
    body = (
        body[: body.index("            q1 += args.nb01;")]
        + body[body.index("        }\n\n        y1 +=") :]
    )
    s[MV] = shader[:i] + body + shader[j:]
    return s


if __name__ == "__main__":
    build_variants((*MODES, "reorder4"), HASHES, patch_sources)
