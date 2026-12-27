"""Emit sorted packed FA indices directly into private TOP_K_MASK storage."""

from . import build_proof
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_short_q6 import HASHES

MODES = ("control", "maskTickets")
MISC = "kernels/misc.metal"

# The extra graph guard checks the real use counts, including a possible
# reshape which is absent from the encoder's list of nonempty operations.
CHECK = r"""
static int mp_mask_capacity(const ggml_cgraph * gf, int first, int last, size_t smem) {
    if (!gf || !gf->use_counts || first < 0 || first >= last || last >= gf->n_nodes ||
        smem < 8256 || OP_FLASH_ATTN_EXT_VEC_NCPSG != 32) return 0;
    const auto * t = gf->nodes[first];
    const auto * fa = gf->nodes[last];
    if (t->op != GGML_OP_TOP_K_MASK || fa->op != GGML_OP_FLASH_ATTN_EXT ||
        t->view_src || !t->data || uintptr_t(t->data)%4 || t->type != GGML_TYPE_F16 ||
        !ggml_is_contiguous(t) || !ggml_is_matrix(t) || !fa->src[3]) return 0;
    const auto * view = fa->src[3];
    int ids[3] = {first};
    ggml_op ops[3] = {GGML_OP_TOP_K_MASK};
    int n = 1;
    if (view != t) {
        if (view->op != GGML_OP_RESHAPE || view->src[0] != t || view->view_src != t ||
            view->view_offs || view->data != t->data || !ggml_are_same_shape(t,view) ||
            !ggml_are_same_stride(t,view) || view->type != t->type) return 0;
        int index = first+1;
        while (index < last && gf->nodes[index] != view) ++index;
        if (index == last) return 0;
        ids[n] = index;
        ops[n++] = GGML_OP_RESHAPE;
    }
    ids[n] = last;
    ops[n++] = GGML_OP_FLASH_ATTN_EXT;
    if (!ggml_can_fuse_subgraph_ext(gf,ids,n,ops,&last,1)) return 0;
    const int64_t kv=t->ne[0], rows=t->ne[1];
    if (kv <= 0 || kv > 65535 || rows < 256 || rows > 65535 ||
        fa->op_params[1] || fa->op_params[2] || fa->src[4] || fa->src[5] || fa->src[6] || fa->src[7]) return 0;
    const int cap=fa->op_params[4];
    if (cap < 1024 || cap > 4096 || 2*GGML_PAD(cap,32) > kv) return 0;
    const auto * q=fa->src[0], * k=fa->src[1], * v=fa->src[2];
    if (!q || !k || !v || q->type != GGML_TYPE_F32 || q->ne[0]!=256 ||
        q->ne[1]!=rows || q->ne[2]<=0 || q->ne[2]>65535 || q->ne[3]!=1 ||
        k->type!=GGML_TYPE_F16 || v->type!=k->type || !ggml_are_same_shape(k,v) ||
        k->ne[0]!=256 || k->ne[1]!=kv || k->ne[2]<=0 || k->ne[2]>q->ne[2] ||
        q->ne[2]%(8*k->ne[2]) || k->ne[3]!=1 ||
        k->nb[1]>UINT32_MAX/kv || v->nb[1]>UINT32_MAX/kv ||
        ggml_metal_tuning::fa_vec_baseline_cfg(256,256).NE != 1) return 0;
    const auto * mask=t->src[0], * top=t->src[1], * score=t->src[2];
    const auto * blocks=t->src[3], * extra=t->src[4];
    if (!mask || !top || !score || !blocks || !extra ||
        mask->type!=GGML_TYPE_F16 || !ggml_is_vector(mask) || mask->ne[0]!=kv ||
        mask->nb[0]!=2 || top->type!=GGML_TYPE_I32 || score->type!=GGML_TYPE_F32 ||
        blocks->type!=GGML_TYPE_I32 || extra->type!=GGML_TYPE_I32 ||
        blocks->ne[0]<1 || blocks->ne[0]>32 || blocks->ne[1]!=score->ne[0] ||
        !ggml_is_matrix(blocks) || top->ne[0]>score->ne[0]) return 0;
    for (const auto * a : {top,score,extra}) {
        if (!ggml_is_matrix(a) || a->ne[1]!=rows || a->ne[0]<=0 || a->ne[0]>65535) return 0;
    }
    const auto separate = [t](const ggml_tensor * a) {
        const uintptr_t p=uintptr_t(t->data), b=uintptr_t(a->data);
        return b && (b < p ? p-b >= ggml_nbytes(a) : b-p >= ggml_nbytes(t));
    };
    for (const auto * a : {mask,top,score,blocks,extra,q,k,v,fa}) {
        if (!separate(a)) return 0;
    }
    return cap;
}
"""

METHOD = """
    const ggml_tensor * mp_ticket_owner = nullptr;
    int mp_ticket_capacity(int idx, int next, size_t smem) const {
        return mp_mask_capacity(gf, idxs[idx], idxs[next], smem);
    }
"""

LAUNCH = r"""
    if (ctx->use_fusion() && !ctx->mp_ticket_owner && idx+1 < ctx->n_nodes() &&
        ctx->node(idx+1)->op == GGML_OP_FLASH_ATTN_EXT && bid.offs%4 == 0) {
        int cap = ctx->mp_ticket_capacity(idx,idx+1,
                ggml_metal_device_get_props(ctx->dev)->max_theadgroup_memory_size);
        if (cap) {
            const char * name="kernel_mp_mask_tickets";
            auto p=ggml_metal_library_get_pipeline(lib,name);
            if (!p.pipeline) p=ggml_metal_library_compile_pipeline(lib,name,name,nullptr);
            if (p.pipeline && ggml_metal_pipeline_max_theads_per_threadgroup(p)>=256) {
                ggml_metal_encoder_set_pipeline(enc,p);
                ggml_metal_encoder_set_bytes(enc,&args,sizeof(args),0);
                ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(mask),1);
                ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(top_k),2);
                ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(score),3);
                ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(blocks),4);
                ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(extra),5);
                ggml_metal_encoder_set_buffer(enc,bid,6);
                ggml_metal_encoder_set_bytes(enc,&cap,sizeof(cap),7);
                ggml_metal_encoder_dispatch_threadgroups(enc,op->ne[1],1,1,256,1,1);
                ctx->mp_ticket_owner = ctx->node(idx+1);
                if (std::getenv("MP_TRACE_VERIFY"))
                    std::fprintf(stderr,"MP_MASK_TICKETS %d %lld %d\n",n_kv,(long long)op->ne[1],cap);
                return 1;
            }
        }
    }
"""

CONSUME = """        if (ctx->mp_ticket_owner == op) {
            GGML_ASSERT(mp_packed);
            ctx->mp_ticket_owner = nullptr;
            bid_idx = bid_src3;
            need_sync = true;
        } else """

# One group owns one complete row. Duplicate picks set the same bit.
# Compact by ascending cell number, independent of the order returned by TOP_K.
SHADER = """
kernel void kernel_mp_mask_tickets(
        constant ggml_metal_kargs_top_k_mask & args,
        device const ushort * mask,
        device const char * top,
        device const char * score,
        device const char * blocks,
        device const char * extra,
        device uint * dst,
        constant int & cap,
        uint row [[threadgroup_position_in_grid]],
        ushort tid [[thread_index_in_threadgroup]],
        ushort lane [[thread_index_in_simdgroup]],
        ushort sid [[simdgroup_index_in_threadgroup]]) {
    threadgroup atomic_uint words[2048];
    threadgroup uint totals[8];
    const uint width = (uint(args.n_kv)+31)/32;
    for (uint i=tid; i<width; i+=256) atomic_store_explicit(words+i,0u,memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i=tid; i<args.n_top+args.n_extra; i+=256) {
        int p=0;
        const bool tail=i>=args.n_top;
        if (!tail) {
            p=*(device const int *)(top + row*args.nbk1 + i*args.nbk0);
            if (p<0 || p>=args.n_pick ||
                !(*(device const float *)(score + row*args.nbs1 + p*args.nbs0)>-INFINITY)) continue;
        }
        for (int j=0; j<(tail ? 1 : args.n_blk); ++j) {
            const int cell=tail
                ? *(device const int *)(extra + row*args.nbe1 + (i-args.n_top)*args.nbe0)
                : *(device const int *)(blocks + j*args.nbb0 + p*args.nbb1);
            if (cell>=0 && cell<args.n_kv && (mask[cell]&0x7c00u)!=0x7c00u)
                atomic_fetch_or_explicit(words+(cell>>5),1u<<(cell&31),memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint begin=tid*width/256, end=(tid+1)*width/256;
    uint count=0;
    for (uint w=begin; w<end; ++w)
        count+=popcount(atomic_load_explicit(words+w,memory_order_relaxed));
    const uint subtotal=simd_sum(count);
    uint cursor=simd_prefix_exclusive_sum(count);
    if (lane==0) totals[sid]=subtotal;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint total=0;
    for (ushort i=0; i<8; ++i) {
        if (i<sid) cursor+=totals[i];
        total+=totals[i];
    }
    const uint padded=(uint(cap)+31)&~31u;
    dst+=row*padded;
    for (uint w=begin; w<end && cursor<uint(cap); ++w) {
        uint selected=atomic_load_explicit(words+w,memory_order_relaxed);
        while (selected && cursor<uint(cap)) {
            const uint cell=32*w+ctz(selected);
            dst[cursor++]=cell|(uint(mask[cell])<<16);
            selected&=selected-1;
        }
    }
    for (uint i=min(total,uint(cap))+tid; i<padded; i+=256) dst[i]=0xffffffffu;
}
"""


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = build_proof.patch_sources(raw, "control")
    if mode == "control":
        return src
    host = replace_once(
        src[HOST], "struct ggml_metal_op {", CHECK + "struct ggml_metal_op {" + METHOD
    )
    mark = "    // the fill covers the whole dst, the scatter overwrites the kept cells with the mask values"
    host = replace_once(host, mark, LAUNCH + mark)
    mark = "        if (use_sparse) {\n            assert(ggml_metal_op_flash_attn_ext_extra_idx(op) != 0);"
    src[HOST] = replace_once(host, mark, CONSUME + mark.lstrip())
    src[MISC] += SHADER
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
