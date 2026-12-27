"""Run two Q5_K/Q6_K products sharing an input in one Metal dispatch."""

from . import build_shared_projection as pair, build_q5_lanes
from .build_moe import replace_once, build_variants
from .build_shared_projection import HASHES, HOST, MV, HEADER, TABLE

MODES = ("control", "plan", "linear", "alternating", "paired", "adjacent")
# Each column quartet maps to two column pairs for Q5 and one
# quartet for Q6. A job handles four Q5 rows or two Q6 rows.
KERNEL = """
kernel void kernel_mp_mixed(constant int * shape,
                            device const char * left,
                            device const char * right,
                            device const char * input,
                            device char * a,
                            device char * b,
                            uint2 tile [[threadgroup_position_in_grid]],
                            ushort lane [[thread_index_in_simdgroup]],
                            ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint nj=shape[1]/2, nk=shape[3]/2;
    uint job=tile.x*@N@+sg;
    @MAP@
    const bool first=job<nj;
    if (!first) job-=nj;
    const bool q5=shape[first ? 4 : 5]==5;
    const uint m=shape[first ? 1 : 3];
    ggml_metal_kargs_mul_mv args={};
    args.ne00=shape[0]; args.ne01=m;
    args.ne0=m; args.ne1=shape[2];
    args.nb01=(shape[0]/256)*(q5 ? sizeof(block_q5_K) : sizeof(block_q6_K));
    args.nb11=shape[0]*sizeof(float);
    device const char * w=first ? left : right;
    device char * out=first ? a : b;
    if (q5) {
        const uint row=@ROW@, pair=@COL@;
        mp_job5<4,ggml_metal_kargs_mul_mv>(args,w,input,out,nullptr,uint3(row,2*tile.y+pair,0),lane,0);
    } else {
        mp_job6<2,ggml_metal_kargs_mul_mv>(args,w,input,out,nullptr,uint3(job,tile.y,0),lane,0);
    }
}
"""
MAP = """
    const uint common=min(nj,nk);
    if (job<2*common) job=job/2+(job%2)*nj;
    else if (nj>nk) job-=nk;
"""


def job(src, q, name):
    i = src.index("void kernel_mul_mv_" + name + "_impl(")
    j = src.index("\n}", i) + 2
    body = src[i:j].replace("kernel_mul_mv_" + name + "_impl", "mp_job" + str(q))
    for suffix in ("nsg", "r2", "r3", "ne12"):
        body = body.replace("FC_mul_mv_" + suffix, "1")
    return "template<int nr0, typename args_t>\n" + body + "\n"


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    if mode in ("control", "plan"):
        return pair.patch_sources(raw, mode)
    return apply(pair.patch_sources(raw, "plan"), mode)


def apply(src, mode):
    if mode not in MODES[2:]:
        raise ValueError(mode)
    # Extract the existing arithmetic from the pinned sources. Keep regular
    # dispatch unchanged for every other op, including non-target graphs.
    q5 = build_q5_lanes.apply(src.copy(), "reorder4")[MV]
    both = job(q5, 5, "q5_K_f32_reuse") + job(src[MV], 6, "q6_K_f32_tokens")
    groups = 4 if mode == "adjacent" else 2
    kernel = KERNEL.replace("@N@", str(groups)).replace(
        "@MAP@", MAP if mode == "alternating" else ""
    )
    nearby = mode in ("adjacent", "paired")
    kernel = kernel.replace("@ROW@", "job/2" if nearby else "job%(m/4)").replace(
        "@COL@", "job%2" if nearby else "job/(m/4)"
    )
    src[MV] += "\n" + both + kernel
    check = (
        pair.CHECK.replace("mp_pair8_check", "mp_mixed_check")
        .replace("x->ne[0]<128", "x->ne[0]<1024")
        .replace("x->ne[0]%32", "x->ne[0]%256")
    )
    check = replace_once(check, "!ggml_are_same_shape(a,b)", "b->ne[1]!=x->ne[1]")
    check = replace_once(
        check,
        "w->type!=GGML_TYPE_Q8_0",
        """(w->type!=GGML_TYPE_Q5_K && w->type!=GGML_TYPE_Q6_K) ||
            out->ne[0]<256 || out->ne[0]>65536 || out->ne[0]%8""",
    )
    key = "    GGML_METAL_FUSION_MP_GATE,"
    src[HEADER] = replace_once(
        src[HEADER], key, "    GGML_METAL_FUSION_MP_MIXED,\n" + key
    )
    key = "static const std::vector<ggml_metal_fusion> ggml_metal_fusions = {"
    src[TABLE] = replace_once(
        src[TABLE],
        key,
        check
        + key
        + """
    { GGML_METAL_FUSION_MP_MIXED, { GGML_OP_MUL_MAT, GGML_OP_MUL_MAT }, {0}, true, mp_mixed_check },
""",
    )
    launch = (
        pair.LAUNCH.replace("MP_PAIR8", "MP_MIXED")
        .replace("@BUFFER@", "ggml_metal_get_buffer_id")
        .replace("kernel_mp_shared8", "kernel_mp_mixed")
    )
    launch = replace_once(
        launch,
        "op->src[0]->type==GGML_TYPE_Q8_0",
        "(op->src[0]->type==GGML_TYPE_Q5_K || op->src[0]->type==GGML_TYPE_Q6_K)",
    )
    launch = replace_once(
        launch,
        "int shape[4]={int(x->ne[0]),int(op->ne[0]),int(op->ne[1]),0};",
        """int shape[6]={int(x->ne[0]),int(op->ne[0]),int(op->ne[1]),int(other->ne[0]),
                        op->src[0]->type==GGML_TYPE_Q5_K ? 5 : 6,other->src[0]->type==GGML_TYPE_Q5_K ? 5 : 6};""",
    )
    launch = replace_once(
        launch,
        "shape[1]/@ROWS@,shape[2]/4,1,32,4",
        f"(shape[1]+shape[3])/{2 * groups},shape[2]/4,1,32,{groups}",
    )
    launch = launch.replace("MP_TWIN %d %d %d", "MP_MIXED %d %d %d %d %d %d").replace(
        "shape[0],shape[1],shape[2]);",
        "shape[0],shape[1],shape[2],shape[3],shape[4],shape[5]);",
    )
    key = "int ggml_metal_op_mul_mat(ggml_metal_op_t ctx, int idx) {\n    ggml_tensor * op = ctx->node(idx);"
    src[HOST] = replace_once(src[HOST], key, key + launch)
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
