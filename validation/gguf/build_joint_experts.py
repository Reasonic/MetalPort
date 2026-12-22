"""Build isolated whole-block MoE verification schedules for b13044."""

from .build_decode_rows import MV
from .build_fusion_v5 import TABLE, HEADER
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_short_q6 import HASHES

MODES = ("control", "save", "sorted", "striped", "lanes", "wide", "wide-lanes")

# Scratch is the first 512 bytes of a dead, private projection. Require a
# disjoint allocation even if the allocator recycled one projection for GLU.
DECL = """int mp_plan_buffer(const struct ggml_tensor * const * nodes);

"""
CHECK = """
int mp_plan_buffer(const ggml_tensor * const * nodes) {
    const auto * gate = nodes[0];
    const auto * down = nodes[3];
    for (int i = 0; i < 2; ++i) {
        const auto * tmp = nodes[i];
        if (!tmp->data || uintptr_t(tmp->data)%16 || ggml_nbytes(tmp)<512) continue;
        bool ok = true;
        const ggml_tensor * live[] = {gate->src[0], gate->src[1], gate->src[2], nodes[1]->src[0],
                               nodes[2], down->src[0], down};
        for (const auto * t : live) {
            if (mp_overlaps(tmp, t)) ok = false;
        }
        if (ok) return i;
    }
    return -1;
}

static bool mp_joint_check(const ggml_metal_fusion * fusion, const ggml_tensor * const * nodes,
        const ggml_cgraph * gf, const int * indices, int idx, ggml_metal_fusion_mode mode) {
    const auto * gate = nodes[0];
    const auto * ids = gate->src[2];
    const auto * glu = nodes[2];
    const auto * down = nodes[3];
    const auto * w = down->src[0];
    if (!mp_expert_check(fusion, nodes, gf, indices, idx, mode) ||
        gate->src[0]->type != GGML_TYPE_IQ4_XS || ids->ne[0]!=8 || ids->ne[1]!=4 ||
        down->src[1]!=glu || down->src[2]!=ids || w->type!=GGML_TYPE_Q4_K ||
        w->ne[0]!=512 || w->ne[1]%16 || w->ne[2]!=gate->src[0]->ne[2] || w->ne[3]!=1 ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(down) || down->type!=GGML_TYPE_F32 ||
        ggml_get_src_scale(down,0) || ggml_get_src_scale(down,1) ||
        ggml_prec_get_src(down,1)!=GGML_PREC_UNDEFINED) return false;
    if (mode == GGML_METAL_FUSION_FULL &&
        (mp_plan_buffer(nodes)<0 || uintptr_t(w->data)%4 || uintptr_t(down->data)%4 ||
         mp_overlaps(w, glu) || mp_overlaps(w, down) || mp_overlaps(glu, down))) return false;
    const ggml_op ops[] = {GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU, GGML_OP_MUL_MAT_ID};
    return ggml_can_fuse_subgraph_ext(gf, indices+idx, 4, ops, indices+idx+3, 1);
}
"""

ENCODE = r"""
            if (fusion && n==4 && ggml_metal_fusion_get_id(fusion)==GGML_METAL_FUSION_MP_JOINT) {
                const ggml_tensor * nodes[] = {op, ctx->node(idx+1), ctx->node(idx+2), ctx->node(idx+3)};
                const int scratch = mp_plan_buffer(nodes);
                GGML_ASSERT(scratch>=0);
                auto plan = ggml_metal_get_buffer_id(ctx->node(idx+scratch));
                auto glu = ggml_metal_get_buffer_id(ctx->node(idx+2));
                auto * down = ctx->node(idx+3);
                auto bind = [&](const char * name) {
                    auto p = ggml_metal_library_get_pipeline(lib, name);
                    if (!p.pipeline) p = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
                    ggml_metal_encoder_set_pipeline(enc, p);
                    ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
                    ggml_metal_encoder_set_buffer(enc, plan, 1);
                };
                if (@SORT@) {
                    bind("kernel_mp_plan");
                    ggml_metal_encoder_set_buffer(enc, bid_src2, 2);
                    ggml_metal_encoder_dispatch_threadgroups(enc, 1,1,1,32,1,1);
                    ggml_metal_op_concurrency_reset(ctx);
                }
                bind("kernel_mp_joint_glu");
                ggml_metal_encoder_set_buffer(enc, bid_src0, 2);
                ggml_metal_encoder_set_buffer(enc, bid_src1, 3);
                ggml_metal_encoder_set_buffer(enc, glu, 4);
                ggml_metal_encoder_set_buffer(enc, bid_src2, 5);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(ctx->node(idx+1)->src[0]), 6);
                ggml_metal_encoder_set_threadgroup_memory_size(enc, 32*sizeof(float), 0);
                ggml_metal_encoder_dispatch_threadgroups(enc, ne01/4,1,32,32,2,1);
                ggml_metal_op_concurrency_reset(ctx);
                args.ne0 = down->ne[0];
                args.nb01 = down->src[0]->nb[1];
                args.nb02 = down->src[0]->nb[2];
                bind("kernel_mp_joint_down");
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(down->src[0]), 2);
                ggml_metal_encoder_set_buffer(enc, glu, 3);
                ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(down), 4);
                ggml_metal_encoder_dispatch_threadgroups(enc, down->ne[0]/16,1,32,32,2,1);
                if (std::getenv("MP_TRACE_VERIFY")) {
                    std::fprintf(stderr,"MP_JOINT %d %d %lld\n",ne00,ne01,(long long)down->ne[0]);
                }
                ctx->count_fusions(fusion);
                return 4;
            }
"""

PLAN = """
// Stable rank within one SIMD group. Descriptors contain expert, logical
// slot, peer slot and row half (2 means the slot runs alone).
kernel void kernel_mp_plan(constant ggml_metal_kargs_mul_mv_id & a,
        device int4 * plan, device const char * ids,
        ushort lane [[thread_index_in_simdgroup]]) {
    const int expert = ((device const int *)(ids+(lane/8)*a.nbi1))[lane%8];
    uint rank = 0, mask = 0;
    for (ushort j=0; j<32; ++j) {
        const int other = simd_shuffle(expert, j);
        rank += uint(other<expert || (other==expert && j<lane));
        if (other==expert) mask |= 1u<<j;
    }
    const uint bit = 1u<<lane;
    const uint before = mask & (bit-1);
    const uint after = mask & ~(bit | (bit-1));
    const bool odd = popcount(before)%2;
    const bool pair = expert>=0 && (odd || after);
    const uint peer = pair ? (odd ? 31u-clz(before) : ctz(after)) : lane;
    plan[rank] = int4(expert, lane, peer, pair ? int(odd) : 2);
}

kernel void kernel_mp_joint_glu(
        constant ggml_metal_kargs_mul_mv_id & a,
        device int4 * plan,
        device const char * gate,
        device const char * input,
        device float * output,
        device const char * ids,
        device const char * up,
        threadgroup float * scratch [[threadgroup(0)]],
        uint3 group [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    constexpr uint rows = 2;
    const uint slot = group.z;
    @ROUTE@
    if (route.x < 0) return;
    const uint dest = sg ? route.z : route.y;
    const uint physical = @PHYSICAL@;
    const uint row = group.x*4 + (route.w==2 ? sg : route.w)*rows;
    const ulong base = route.x*a.nb02 + row*a.nb01;
    const device float * y = (device const float *)(input + (dest/8)*a.nb12);
    if (sg == 0) scratch[lane] = kvalues_iq4nl_f[lane%16];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const device block_iq4_xs * gptr = (device const block_iq4_xs *)(gate+base);
    const device block_iq4_xs * uptr = (device const block_iq4_xs *)(up+base);
    const float2 products = mp_short_product<rows>(a, gptr, y, scratch, uptr, lane);
    const float g = products.x, u = products.y;
    if (lane < rows) output[@WRITE@+lane] = (g/(1.0f + exp(-g)))*u;
}

"""
SAVE = """const int expert = ((device const int *)(ids+(slot/8)*a.nbi1))[slot%8];
    const int candidate = ((device const int *)(ids+(lane/8)*a.nbi1))[lane%8];
    const uint mask = simd_sum(candidate == expert ? 1u << lane : 0u);
    const uint bit = 1u << slot;
    const uint before = mask & (bit-1);
    const uint after = mask & ~(bit | (bit-1));
    const bool odd = popcount(before)%2;
    const bool pair = expert>=0 && (odd || after);
    const uint peer = pair ? (odd ? 31u-clz(before) : ctz(after)) : slot;
    const int4 route = int4(expert, slot, peer, pair ? int(odd) : 2);
    if (group.x==0 && sg==0 && lane==0) plan[slot]=route;"""

DOWN = """
kernel void kernel_mp_joint_down(constant ggml_metal_kargs_mul_mv_id & a,
        device const int4 * plan, device const char * weights, device const float * input,
        device float * output, uint3 group [[threadgroup_position_in_grid]],
        ushort lane [[thread_index_in_simdgroup]], ushort sg [[simdgroup_index_in_threadgroup]]) {
    const uint slot = group.z;
    const int4 route = plan[slot];
    const uint dest = sg ? route.z : route.y;
    const uint physical = @PHYSICAL@;
    const uint row = route.w==2 ? sg : route.w;
    device float * dst = output + dest*a.ne0;
    if (route.x<0) {
        if (lane<8) dst[group.x*16+8*sg+lane]=0;
        return;
    }
    const device char * src0 = weights + route.x*a.nb02;
    const device char * src1 = (device const char *)(input+physical*@PITCH@);
    mp_joint_dot<4>(a, src0, src1, (device char *)dst, uint3(group.x,0,0), lane, row);
}
"""


def register(src, check):
    marker = "    GGML_METAL_FUSION_MP_EXPERT,"
    hdr = replace_once(
        src[HEADER], marker, "    GGML_METAL_FUSION_MP_JOINT,\n" + marker
    )
    marker = "struct ggml_metal_device_props;"
    src[HEADER] = replace_once(hdr, marker, marker + "\n" + DECL)
    marker = "static bool mp_replay_conv_check("
    table = replace_once(src[TABLE], marker, check + marker)
    marker = "    { GGML_METAL_FUSION_MP_EXPERT,"
    src[TABLE] = replace_once(
        table,
        marker,
        """    { GGML_METAL_FUSION_MP_JOINT,
      { GGML_OP_MUL_MAT_ID, GGML_OP_MUL_MAT_ID, GGML_OP_GLU, GGML_OP_MUL_MAT_ID },
      {}, true, mp_joint_check },
"""
        + marker,
    )


def apply(src, mode, *, include_pattern=True):
    if mode not in MODES:
        raise ValueError(mode)
    if mode == "control":
        return src
    sort = mode in ("sorted", "striped")
    wide = mode.startswith("wide")
    lanes = mode.endswith("lanes")
    striped = mode == "striped"
    if include_pattern:
        register(src, CHECK)
    marker = "            if (fusion && n == 3 && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_MP_EXPERT)"
    code = ENCODE.replace("@SORT@", str(sort).lower())
    if wide:
        code = replace_once(code, "ne01/4,1,32,32,2,1", "ne01/8,1,32,32,4,1")
    src[HOST] = replace_once(src[HOST], marker, code + marker)
    s = src[MV]
    start = s.rindex("template<", 0, s.index("void kernel_mul_mv_q4_K_f32_lanes("))
    fn = s[start : s.index("\n}", start) + 2]
    fn = replace_once(fn, "kernel_mul_mv_q4_K_f32_lanes", "mp_joint_dot")
    fn = replace_once(fn, "        threadgroup  char * shmem,\n", "")
    fn = replace_once(fn, "FC_mul_mv_nsg", "2")
    # Each workgroup receives one already-offset expert and activation.
    fn = (
        fn[: fn.index("    const uint i12 =")]
        + """    const uint64_t offset0 = first_row*args.nb01;
    const uint64_t offset1 = 0;
"""
        + fn[fn.index("    device const block_q4_K * x =") :]
    )
    if striped:
        fn = replace_once(
            fn,
            "y + ix * QK_K + 64 * iq + 8 * ir",
            "y + (ix * QK_K + 64 * iq)*32 + 8 * ir",
        )
        for i in (32, 128, 160):
            fn = replace_once(fn, f"y4[i+{i:3}]", f"y4[i+{i}*32]")
    kernels = PLAN.replace(
        "@ROUTE@", "const int4 route = plan[slot];" if sort else SAVE
    )
    if wide:
        # Four equal routes share one row pair across four SIMD groups.
        # Otherwise issue two of the original two-group tiles side by side.
        a = kernels.index("    const uint dest =")
        b = kernels.index("    const ulong base =", a)
        kernels = (
            kernels[:a]
            + """    const bool quad = popcount(mask)==4;
    uint dest = sg%2 ? route.z : route.y;
    if (quad) {
        uint active = mask;
        for (ushort i=0; i<sg; ++i) active &= active-1;
        dest = ctz(active);
    }
    const uint physical = dest;
    const uint quarter = quad ? popcount(before) :
        (sg/2)*2 + (route.w==2 ? sg%2 : route.w);
    const uint row = group.x*8 + quarter*rows;
"""
            + kernels[b:]
        )
    write = "physical*512 + row"
    if striped:
        write = "(row/32*32 + physical)*32 + row%32"
    if lanes:
        # Transpose the four eight-float segments per Q4_K lane as we write
        # SwiGLU. The consumer then reads 32 adjacent values per lane.
        write = "physical*512 + (row&256) + (row&64)*2 + (row&24)*4 + (row&128)/8 + (row&32)/4 + (row&7)"
        fn = replace_once(fn, "y + ix * QK_K + 64 * iq + 8 * ir", "y + (tiisg%16)*32")
        for before, after in ((32, 8), (128, 16), (160, 24)):
            fn = replace_once(fn, f"y4[i+{before:3}]", f"y4[i+{after}]")
    kernels = replace_once(kernels, "@WRITE@", write)
    physical = (
        "sg && route.w!=2 ? (route.w ? slot-1 : slot+1) : slot" if sort else "dest"
    )
    src[MV] = (
        s
        + "\n"
        + (kernels + fn + DOWN)
        .replace("@PHYSICAL@", physical)
        .replace("@PITCH@", "32" if striped else "512")
    )
    return src


def patch_sources(raw, mode):
    from .build_engine import shared_sources

    return apply(shared_sources(raw, "q5four"), mode)


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
