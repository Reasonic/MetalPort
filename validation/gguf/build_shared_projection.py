"""Join equal Q8_0 projections of a shared activation in one verification dispatch."""

from pathlib import Path
from .build_moe import build_variants, replace_once
from .build_projection_plan import HASHES as BASE, apply as plan
from .build_projection_stage import BUFFER, HASHES as STAGE
from .build_prefill import HOST
from .build_decode_rows import MV
from .build_fusion_v5 import HEADER, TABLE

OBJC = "ggml-metal-device.m"
HASHES = {
    **BASE,
    BUFFER: STAGE[BUFFER],
    OBJC: "c02cf1fa17e8a62c079658840b316ca774e0a9f567ac9ca0320c2ce44aed9087",
}
MODES = ("control", "plan", "twin1", "twin2", "planes1", "planes2")

CHECK = """
static bool mp_pair8_check(const ggml_metal_fusion *, const ggml_tensor * const * nodes,
        const ggml_cgraph *, const int *, int, ggml_metal_fusion_mode mode) {
    const auto * a=nodes[0], * b=nodes[1];
    const auto * x=a->src[1];
    if (!x || x!=b->src[1] || x->type!=GGML_TYPE_F32 || !ggml_is_matrix(x) ||
        !ggml_is_contiguous(x) || x->ne[0]<128 || x->ne[0]>65536 || x->ne[0]%32 ||
        (x->ne[1]!=4 && x->ne[1]!=8) || !ggml_are_same_shape(a,b) ||
        a->ne[0]<32 || a->ne[0]>65536 || a->ne[0]%2 || a->ne[1]!=x->ne[1]) return false;
    for (const auto * out : {a,b}) {
        const auto * w=out->src[0];
        if (!w || w->type!=GGML_TYPE_Q8_0 || w->ne[0]!=x->ne[0] || w->ne[1]!=out->ne[0] ||
            !ggml_is_matrix(w) || !ggml_is_contiguous(w) || !ggml_is_matrix(out) || !ggml_is_contiguous(out) ||
            out->type!=GGML_TYPE_F32 || out->view_src || ggml_get_src_scale(out,0) ||
            ggml_get_src_scale(out,1) || ggml_prec_get_src(out,1)!=GGML_PREC_UNDEFINED) return false;
        if (mode==GGML_METAL_FUSION_FULL &&
            (!(out->flags & GGML_TENSOR_FLAG_COMPUTE) || uintptr_t(w->data)%2 ||
             uintptr_t(x->data)%4 || uintptr_t(out->data)%4 || mp_overlaps(w,a) ||
             mp_overlaps(w,b) || mp_overlaps(x,out) || mp_overlaps(a,b))) return false;
    }
    return true;
}
"""

LAUNCH = r"""
    if (ctx->use_fusion() && ctx->mp_verify_width==op->ne[1] && (op->ne[1]==4 || op->ne[1]==8) &&
        op->src[0]->type==GGML_TYPE_Q8_0) {
        int n=1;
        const auto * fusion=ctx->can_fuse(idx,GGML_METAL_FUSION_FULL,&n);
        if (fusion && n==2 && ggml_metal_fusion_get_id(fusion)==GGML_METAL_FUSION_MP_PAIR8) {
            const auto * other=ctx->node(idx+1);
            const auto * x=op->src[1];
            auto left=@BUFFER@(op->src[0]);
            auto right=@BUFFER@(other->src[0]);
            if (left.metal && right.metal) {
                const char * name="kernel_mp_shared8";
                auto p=ggml_metal_library_get_pipeline(ctx->lib,name);
                if (!p.pipeline) p=ggml_metal_library_compile_pipeline(ctx->lib,name,name,nullptr);
                if (p.pipeline && ggml_metal_pipeline_max_theads_per_threadgroup(p)>=128) {
                    auto enc=ctx->enc;
                    int shape[4]={int(x->ne[0]),int(op->ne[0]),int(op->ne[1]),0};
                    ggml_metal_encoder_set_pipeline(enc,p);
                    ggml_metal_encoder_set_bytes(enc,shape,sizeof(shape),0);
                    ggml_metal_encoder_set_buffer(enc,left,1);
                    ggml_metal_encoder_set_buffer(enc,right,2);
                    ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(x),3);
                    ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(op),4);
                    ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(other),5);
                    ggml_metal_encoder_dispatch_threadgroups(enc,shape[1]/@ROWS@,shape[2]/4,1,32,4,1);
                    if (std::getenv("MP_TRACE_VERIFY"))
                        std::fprintf(stderr,"MP_TWIN %d %d %d\n",shape[0],shape[1],shape[2]);
                    ctx->count_fusions(fusion);
                    return 2;
                }
            }
        }
    }
"""


def patch_sources(raw, mode):
    from .build_engine import shared_sources

    if mode not in (*MODES, "active2"):
        raise ValueError(mode)
    src = shared_sources(raw, "q5four")
    if mode == "control":
        return src
    plan(src, "plan")
    if mode == "plan":
        return src
    packed = mode.startswith("planes") or mode == "active2"
    if mode == "active2":
        from .build_weight_planes import attach_demand

        attach_demand(src)
    elif packed:
        from .build_weight_planes import attach

        attach(src)
    marker = "    GGML_METAL_FUSION_MP_GATE,"
    src[HEADER] = replace_once(
        src[HEADER], marker, "    GGML_METAL_FUSION_MP_PAIR8,\n" + marker
    )
    marker = "static const std::vector<ggml_metal_fusion> ggml_metal_fusions = {"
    src[TABLE] = replace_once(
        src[TABLE],
        marker,
        CHECK
        + marker
        + """
    { GGML_METAL_FUSION_MP_PAIR8, { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT }, {0}, true, mp_pair8_check },
""",
    )
    marker = "int ggml_metal_op_mul_mat(ggml_metal_op_t ctx, int idx) {\n    ggml_tensor * op = ctx->node(idx);"
    launch = LAUNCH.replace("@ROWS@", mode[-1]).replace(
        "@BUFFER@", "mp_get_planes" if packed else "ggml_metal_get_buffer_id"
    )
    if mode == "active2":
        launch = replace_once(
            launch,
            """            auto left=mp_get_planes(op->src[0]);
            auto right=mp_get_planes(other->src[0]);""",
            """            ggml_metal_buffer_id right={nullptr,0};
            auto left=mp_active_pair(op->src[0],other->src[0],&right);""",
        )
    src[HOST] = replace_once(src[HOST], marker, marker + launch)
    src[MV] += "\n" + Path(__file__).with_name("shared_q8.metal").read_text().replace(
        "@ROWS@", mode[-1]
    ).replace("@PLANES@", str(packed).lower())
    return src


def check_dispatch(mode, log):
    from collections import Counter

    if mode not in MODES:
        raise ValueError(mode)
    calls = Counter(line for line in log.splitlines() if line.startswith("MP_TWIN "))
    expected = Counter()
    if mode.startswith(("twin", "planes")):
        for k, m, n in (
            (2048, 512, 4),
            (1024, 3584, 4),
            (960, 320, 4),
            (1536, 768, 8),
            (1280, 514, 4),
        ):
            expected[f"MP_TWIN {k} {m} {n}"] = 81
        if mode.startswith("twin"):
            expected["MP_TWIN 1024 512 4"] = 81
    if calls != expected:
        raise ValueError(f"Incomplete paired projection coverage {calls}")


if __name__ == "__main__":
    build_variants((*MODES, "active2"), HASHES, patch_sources)
