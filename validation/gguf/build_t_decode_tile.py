"""Opt-in: verify 2-8 tokens with the matrix hardware. Sums are added in another order, so scores differ slightly.

Parent is exactStack. Each lane unpacks its own weights into registers. The unit always
works on 16 tokens, so unused ones stay zero and 4 or 8 tokens cost about the same.
"""
import hashlib

from .build_decode_rows import DEVICE, MV
from .build_exact_stack import patch_sources as parent
from .build_moe import build_variants, replace_once
from .build_short_q6 import HASHES
from .t_decode_tile_kernel import ATTENTION, DENSE, EXPERTS, GATE, KERNEL, SLIM, kernels
from . import build_wide_verify as wide
from .build_fusion_v5 import TABLE
from .build_prefill import HOST

# Staging names a build after this file only, so a new kernel must change it.
KERNEL_SHA = "f744c570a9f9"
if hashlib.sha256(KERNEL.encode()).hexdigest()[:12] != KERNEL_SHA:
    raise ImportError("Kernel changed: update KERNEL_SHA")

TILE = "kernels/mul_mm_tensor.metal"
# Shapes per mode as C++ conditions on type, inputs, outputs and tokens.
SHAPES = {
    "tileCheck": "((q5 && n1 >= 4096) || (q6 && (n0 == 256 || n1 >= 65536) && n1 >= 4096) || (q8 && n0 <= 4096 && n1 >= 2048))",
    "tileDense": "(q5 && n1 >= 4096)",
}
for _name in ("tileWide", "tileGateWide", "tileExpertWide", "tileAttnWide", "tileSlimWide", "tileAttnSlimWide"):  # expert tiles lose: today's kernel is memory-bound
    SHAPES[_name] = SHAPES["tileCheck"]
MODES = ("exactStack", "exactWide", "attnTile", "attnTile4", "attnTile3", *SHAPES)

SELECT = r"""
    {
        const int n0 = ne00, n1 = ne01;
        const bool q5 = tsrc0 == GGML_TYPE_Q5_K, q6 = tsrc0 == GGML_TYPE_Q6_K, q8 = tsrc0 == GGML_TYPE_Q8_0;
        if (verify_width >= 2 && verify_width <= 8 && verify_width == ne11 && op->op == GGML_OP_MUL_MAT &&
            tsrc1 == GGML_TYPE_F32 && ne12 == 1 && ne13 == 1 && ne00 % 256 == 0 && @SHAPE@ &&
            ggml_metal_device_get_props(ggml_metal_library_get_device(lib))->has_tensor &&
            ggml_is_contiguous(op) && ggml_is_contiguous(op->src[0]) &&
            op->src[1]->nb[0] == sizeof(float) && op->src[1]->nb[1] % sizeof(float) == 0) {
            const bool slim = q8 && n1 < 2048;
            const int groups = slim ? @SLIM@ : q8 && ne00 >= 4096 ? 8 : 4;
            snprintf(name, 256, slim ? "kernel_mp_slim_%s_%d" : "kernel_mp_check_%s_%d", ggml_type_name(tsrc0), groups);
            ggml_metal_pipeline_with_params tile = ggml_metal_library_get_pipeline(lib, name);
            if (!tile.pipeline) tile = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
            if (tile.pipeline && ggml_metal_pipeline_max_theads_per_threadgroup(tile) >= 32*groups) {
                if (std::getenv("MP_TRACE_VERIFY")) fprintf(stderr, "MP_TILE_DENSE %s %d %d %d\n", ggml_type_name(tsrc0), n0, n1, int(ne11));
                tile.nr0 = slim ? 16 : q8 ? 32 : 32/groups; // the dispatch multiplies by the group count for K types
                tile.nr1 = 16;
                tile.nsg = groups;
                tile.smem = size_t(groups)*ne11*8*16;
                return tile;
            }
        }
    }
"""

GATE_ENCODE = r"""
        if (ctx->mp_verify_width >= 2 && ctx->mp_verify_width <= 8 && fusion &&
            ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_MP_VERIFY_GATE &&
            ctx->node(idx+1)->ne[0] % 32 == 0) {
            const auto * mix = ctx->node(idx+1);
            const char * name = "kernel_mp_tile_gate";
            auto pipeline = ggml_metal_library_get_pipeline(ctx->lib, name);
            if (!pipeline.pipeline) pipeline = ggml_metal_library_compile_pipeline(ctx->lib,name,name,nullptr);
            if (pipeline.pipeline && ggml_metal_pipeline_max_theads_per_threadgroup(pipeline) >= 128) {
                uint32_t width = uint32_t(mix->ne[0]), tokens = uint32_t(mix->ne[1]);
                float scale = ggml_get_op_params_f32(mix,0);
                auto enc = ctx->enc;
                ggml_metal_encoder_set_pipeline(enc,pipeline);
                ggml_metal_encoder_set_bytes(enc,&width,sizeof(width),0);
                ggml_metal_encoder_set_bytes(enc,&tokens,sizeof(tokens),1);
                ggml_metal_encoder_set_bytes(enc,&scale,sizeof(scale),2);
                ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(op->src[0]),3);
                ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(op->src[1]),4);
                ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(mix->src[0]),5);
                ggml_metal_encoder_set_buffer(enc,ggml_metal_get_buffer_id(mix),6);
                ggml_metal_encoder_set_threadgroup_memory_size(enc,size_t(4)*tokens*128,0);
                ggml_metal_encoder_dispatch_threadgroups(enc,width/32,1,1,32,4,1);
                if (std::getenv("MP_TRACE_VERIFY")) std::fprintf(stderr,"MP_TILE_GATE %u %u\n",width,tokens);
                ctx->count_fusions(fusion);
                return 2;
            }
        }
"""


def patch_gate(src):
    """Join gates and mix at 2 to 8 tokens. Other widths keep the prompt's rule."""
    table = src[TABLE]
    a = table.index("static bool mp_verify_gate_check(")
    b = table.index("\n}", a)
    check = table[a:b]
    check = replace_once(check, "b->ne[0] != 256 || b->ne[1] != 4 ||", "b->ne[0] != 256 || b->ne[1] < 2 || b->ne[1] > 8 ||")
    check = replace_once(check, "mm->ne[1] != 4 ||", "mm->ne[1] != b->ne[1] ||")
    check = replace_once(check, "mix->ne[1] != 4 ||", "mix->ne[1] != b->ne[1] ||")
    src[TABLE] = table[:a] + check + table[b:]
    mark = "        if (ctx->mp_verify_width == 4 && fusion &&\n            ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_MP_VERIFY_GATE) {"
    src[HOST] = replace_once(src[HOST], mark, GATE_ENCODE + mark)


# (SIMD groups for the paired projections, for the down projection)
EXPERT_GROUPS = (4, 2)


def patch_experts(src):
    glu, down = EXPERT_GROUPS
    host = src[HOST]
    a = host.index('                bind(ne21 == 4 ? "kernel_mp_joint_glu" : "kernel_mp_joint_glu_wide");')
    b = host.index("                if (std::getenv(\"MP_TRACE_VERIFY\"))", a)
    old = host[a:b]
    new = replace_once(old, '"kernel_mp_joint_glu" : "kernel_mp_joint_glu_wide"', '"@A" : "@A"')
    new = new.replace('ne21 == 4 ? "@A" : "@A"', f'"kernel_mp_tile_glu_{glu}"')
    new = replace_once(new, "ggml_metal_encoder_set_threadgroup_memory_size(enc, 32*sizeof(float), 0);",
                       f"ggml_metal_encoder_set_threadgroup_memory_size(enc, size_t({2*glu})*ne21*128, 0);\n"
                       "                ggml_metal_encoder_set_threadgroup_memory_size(enc, 16*sizeof(float), 1);")
    new = replace_once(new, "(enc, ne01/4,1,ne20*ne21,32,2,1)", f"(enc, ne01/32,1,ne20*ne21,32,{glu},1)")
    new = replace_once(new, '"kernel_mp_joint_down"', f'"kernel_mp_tile_down_{down}"')
    new = replace_once(new, "ggml_metal_encoder_dispatch_threadgroups(enc, down->ne[0]/16,1,ne20*ne21,32,2,1);",
                       f"ggml_metal_encoder_set_threadgroup_memory_size(enc, size_t({down})*ne21*128, 0);\n"
                       f"                ggml_metal_encoder_dispatch_threadgroups(enc, down->ne[0]/32,1,ne20*ne21,32,{down},1);")
    test = "ggml_metal_device_get_props(ctx->dev)->has_tensor && ne20 == 8 && ne00 == 2048 && ne01 % 32 == 0 && down->ne[0] % 32 == 0 && down->src[0]->ne[0] == 512"
    src[HOST] = host[:a] + "                if (" + test + ") {\n                if (std::getenv(\"MP_TRACE_VERIFY\")) std::fprintf(stderr,\"MP_TILE_EXPERT %d\\n\",int(ne21));\n" + new + "                } else {\n" + old + "                }\n" + host[b:]

# Sparse attention of two to eight tokens. A single one is faster on the old path.
ATTN_ENCODE = r"""
        if (use_sparse && ne01 >= 2 && ne01 <= 8 && ne03 == 1 && ne32 == 1 && !has_bias && !has_sinks && !has_scap && !has_rows && !has_kvpad &&
                ne00 == 256 && ne20 == 256 && kv_type == GGML_TYPE_F16 && op->src[1]->type == GGML_TYPE_F16 && op->src[2]->type == GGML_TYPE_F16 &&
                ne12 > 0 && ne12 == ne22 && ne02 == 8*ne12 && n_kv_max_padded % 32 == 0 && n_kv_max_padded <= 31*32*@B@ && props_dev->has_tensor) {
            auto get = [&](const char * name) {
                auto p = ggml_metal_library_get_pipeline(lib, name);
                return p.pipeline ? p : ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
            };
            auto work = get("kernel_mp_tile_attention_@B@"), join = get("kernel_mp_tile_attention_join");
            if (work.pipeline && join.pipeline) {
                struct { uint32_t tokens, kvheads, list, parts; float scale; uint32_t unused; uint64_t q_token, q_head, k_row, k_head, v_row, v_head, m_row; } a = {
                    uint32_t(ne01), uint32_t(ne12), uint32_t(n_kv_max_padded), uint32_t(n_kv_max_padded + 32*@B@ - 1)/(32*@B@), scale, 0,
                    nb01, nb02, nb11_attn, nb12_attn, nb21_attn, nb22_attn, nb31};
                ggml_metal_encoder_set_pipeline(enc, work);
                ggml_metal_encoder_set_bytes (enc, &a, sizeof(a), 0);
                ggml_metal_encoder_set_buffer(enc, bid_src0, 1);
                ggml_metal_encoder_set_buffer(enc, bid_k, 2);
                ggml_metal_encoder_set_buffer(enc, bid_v, 3);
                ggml_metal_encoder_set_buffer(enc, bid_src3, 4);
                ggml_metal_encoder_set_buffer(enc, bid_idx, 5);
                ggml_metal_encoder_set_buffer(enc, bid_tmp, 6);
                ggml_metal_encoder_dispatch_threadgroups(enc, ne01*ne12, a.parts, 1, 32, 1, 1);
                ggml_metal_op_concurrency_reset(ctx);
                ggml_metal_encoder_set_pipeline(enc, join);
                ggml_metal_encoder_set_bytes (enc, &a, sizeof(a), 0);
                ggml_metal_encoder_set_buffer(enc, bid_tmp, 1);
                ggml_metal_encoder_set_buffer(enc, bid_dst, 2);
                ggml_metal_encoder_dispatch_threadgroups(enc, ne01*ne02, 1, 1, 64, 1, 1);
                if (std::getenv("MP_TRACE_VERIFY")) std::fprintf(stderr, "MP_TILE_ATTN %d %d\n", int(ne01), int(n_kv_max_padded));
                return 1;
            }
        }
"""


ATTN_BLOCKS = 3   # key blocks of 32 per SIMD group


def patch_attention(src, blocks=ATTN_BLOCKS):
    mark = "        if (use_sparse && nqptg == 8 && std::getenv(\"MP_TRACE_VERIFY\")) {"
    src[HOST] = replace_once(src[HOST], mark, ATTN_ENCODE.replace("@B@", str(blocks)) + mark)

SLIM_GROUPS = "(ne00 >= 8192 ? 16 : 8)"


def select(mode):
    shape = SHAPES[mode]
    if "Slim" in mode:
        shape = f"({shape} || (q8 && n0 >= 2048 && n1 >= 256 && n1 < 2048 && ne11 >= 5))"
    return SELECT.replace("@SHAPE@", shape).replace("@SLIM@", SLIM_GROUPS)


def add(src, mode):
    """Patch any stack that keeps exactStack's short-check code."""
    if mode == "exactStack":
        return src
    if "attnTile" in mode or "Attn" in mode:
        patch_attention(src, {"attnTile": 8, "attnTile4": 4}.get(mode, ATTN_BLOCKS))
    if "attnTile" in mode:
        src[TILE] += kernels(ATTENTION)
        return src
    if mode.endswith("Wide"):
        # Expert layers, Q6_K and Q8_0 at 2, 3 and 5 to 8 tokens. Exact.
        old = src[MV]
        src[MV] = old + wide.q6_kernels(old) + wide.q8_kernels(old) + wide.expert_kernels(old)
        src[DEVICE] = replace_once(src[DEVICE], wide.MV_PIPELINE, wide.SELECT + wide.MV_PIPELINE)
        src[TABLE] = wide.patch_table(src[TABLE])
        src[HOST] = wide.patch_host(src[HOST])
        if mode == "exactWide":
            return src
    if mode in ("tileGateWide",):
        patch_gate(src)
    if mode in ("tileExpertWide",):
        patch_experts(src)
    # A mode carries only the kernels it can run.
    src[TILE] += kernels(DENSE, *[k for name, k in (("Gate", GATE), ("Attn", ATTENTION), ("Slim", SLIM), ("Expert", EXPERTS)) if name in mode])
    mark = '    snprintf(base, 256, "kernel_mul_mv_%s_%s%s", ggml_type_name(tsrc0), ggml_type_name(tsrc1), suffix);\n'
    src[DEVICE] = replace_once(src[DEVICE], mark, select(mode) + mark)
    return src


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    return add(parent(raw, "exactStack"), mode)


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
