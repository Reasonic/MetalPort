"""Build b13044 controls and a Metal backend with reusable expert activations."""

from pathlib import Path
from .build_fusion_v5 import HEADER, TABLE, MISC
from . import build_sparse_v9 as previous
from .build_moe import build_variants, replace_once
from .build_pair_v7 import HOST, MATMUL

# The existing expert pair converts each input from float to half on every
# output tile. Convert once while building the route map. No extra allocation
# or barrier is needed when the unused gate tensor is large and disjoint.
STAGE = """
        const auto can_stage = [&]() {
            if (!pair || op->src[0]->type != GGML_TYPE_IQ4_XS || ne11 != 1 ||
                !ggml_is_contiguous(op->src[1]) || ne01 < 256 ||
                ggml_nelements(op->src[1]) > INT32_MAX ||
                ggml_nbytes(op->src[1])/2 > ggml_nbytes(op) ||
                !op->data || uintptr_t(op->data)%16) return false;
            const uintptr_t base = uintptr_t(op->data);
            const auto disjoint = [&](const ggml_tensor * t) {
                const uintptr_t addr = uintptr_t(t->data);
                return addr && (addr >= base ? addr-base >= ggml_nbytes(op) : base-addr >= ggml_nbytes(t));
            };
            return disjoint(op->src[0]) && disjoint(op->src[1]) && disjoint(op->src[2]) &&
                disjoint(ctx->node(idx+1)->src[0]) && disjoint(ctx->node(idx+2));
        };
        const bool stage = can_stage();
        if (stage) {
            const char * name = "kernel_mp_stage";
            auto p = ggml_metal_library_get_pipeline(lib, name);
            if (!p.pipeline) p = ggml_metal_library_compile_pipeline(lib, name, name, nullptr);
            ggml_metal_encoder_set_pipeline(enc, p);
            ggml_metal_encoder_set_buffer(enc, bid_src1, 0);
            bid_src1 = ggml_metal_get_buffer_id(op);
            ggml_metal_encoder_set_buffer(enc, bid_src1, 1);
            // The paired path requires the input width to be divisible by 256.
            ggml_metal_encoder_dispatch_threadgroups(enc, ggml_nelements(op->src[1])/128, 1, 1, 32, 1, 1);
        }

"""
CAST = """
kernel void kernel_mp_stage(
        device const float4 * src,
        device half4 * dst,
        uint pos [[thread_position_in_grid]]) {
    dst[pos] = half4(src[pos]);
}

"""
INSTANCE = """
template [[host_name("kernel_mp_staged_iq4")]] kernel mp_expert_pair_t kernel_mp_expert_pair<block_iq4_xs, half>;
"""


def stage(sources):
    anchor = "        // this barrier is always needed because the next kernel has to wait for the id maps to be computed"
    host = replace_once(sources[HOST], anchor, STAGE + anchor)
    key = "const char * name = op->src[0]->type == GGML_TYPE_IQ4_XS ?"
    sources[HOST] = replace_once(
        host,
        key,
        'const char * name = stage ? "kernel_mp_staged_iq4" :\n                        op->src[0]->type == GGML_TYPE_IQ4_XS ?',
    )
    shader = sources[MATMUL]
    start = shader.index("template <typename Block>\nkernel void kernel_mp_expert_pair")
    end = shader.index("typedef decltype(kernel_mp_expert_pair", start)
    body = shader[start:end]
    body = replace_once(
        body,
        "template <typename Block>",
        "template <typename Block, typename Input = float>",
    )
    body = replace_once(body, "const device float * act", "const device Input * act")
    body = replace_once(
        body,
        "(const device float *)(src1 + (entry/args.ne20)*args.nb12 + slot*args.nb11)",
        "(const device Input *)src1 + ((entry/args.ne20)*args.nb12 + slot*args.nb11)/sizeof(float)",
    )
    for index in (0, 1):
        body = replace_once(
            body,
            f"const device float2x4 *)(act[{index}]",
            f"const device matrix<Input, 2, 4> *)(act[{index}]",
        )
    sources[MATMUL] = shader[:start] + CAST + body + shader[end:]
    key = "kernel_mp_expert_pair<block_q4_K>;"
    sources[MATMUL] = replace_once(sources[MATMUL], key, key + INSTANCE)


PRODUCT = r"""
static bool mp_product_check(const ggml_metal_fusion *, const ggml_tensor * const * nodes,
        const ggml_cgraph * gf, const int * indices, int idx, ggml_metal_fusion_mode mode) {
    // Keep the allocator's graph invariant across prefill and decode. This
    // optional fusion may only consume nodes in the current encoder chunk.
    if (mode != GGML_METAL_FUSION_FULL) return false;
    const auto * sig = nodes[0];
    const auto * gate = sig->src[0];
    const bool side = nodes[1]->op == GGML_OP_UNARY;
    const auto * out = nodes[side ? 2 : 1];
    const auto * x = out->src[0];
    if (ggml_get_unary_op(sig) != GGML_UNARY_OP_SIGMOID || out->src[1] != sig || x == sig ||
        !ggml_are_same_shape(x, sig) || !ggml_are_same_shape(gate, sig) ||
        !ggml_are_same_shape(out, sig) || gate->type != GGML_TYPE_F32 ||
        sig->type != GGML_TYPE_F32 || x->type != GGML_TYPE_F32 || out->type != GGML_TYPE_F32 ||
        !ggml_is_contiguous(x) || !ggml_is_contiguous(out) || gate->nb[0] != 4 ||
        ggml_nelements(out) > INT32_MAX || ggml_nelements(out) < 65536 ||
        gate->ne[3] != 1 || gate->nb[1] != 4*gate->ne[0] ||
        (gate->ne[0]*gate->ne[1])%512 || gate->nb[2]%16 ||
        ggml_nbytes(gate)/16 > INT32_MAX || gate->nb[2]/16 > INT32_MAX) return false;
    const ggml_op ops3[] = {GGML_OP_UNARY, GGML_OP_UNARY, GGML_OP_MUL};
    const ggml_op ops2[] = {GGML_OP_UNARY, GGML_OP_MUL};
    if (!ggml_can_fuse_subgraph_ext(gf, indices + idx, side ? 3 : 2,
            side ? ops3 : ops2, indices + idx + 1, side ? 2 : 1)) return false;
    for (const auto * input : {gate, x}) {
        if (uintptr_t(input->data)%16 || (input->data != out->data && mp_overlaps(input, out))) return false;
    }
    if (uintptr_t(out->data)%16 || (out->data == gate->data && !ggml_is_contiguous(gate))) return false;
    if (side) {
        // Preserve a small, independent sigmoid scheduled between the two nodes.
        const auto * aux = nodes[1];
        if (ggml_get_unary_op(aux) != GGML_UNARY_OP_SIGMOID || ggml_nelements(aux) >= 65536 ||
            aux->src[0] == sig || x == aux) return false;
        for (const auto * t : {gate, x, out}) {
            if (mp_overlaps(t, aux) || mp_overlaps(t, aux->src[0])) return false;
        }
    }
    return true;
}
"""

PRODUCT_ENCODE = """
        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_MP_PRODUCT) {
            if (n == 3) {
                const int done = ggml_metal_op_unary(ctx, idx+1);
                GGML_ASSERT(done == 1);
            }
            const auto * gate = op->src[0];
            const auto * out = ctx->node(idx+n-1);
            auto enc = ctx->enc;
            const char * name = "kernel_mp_sigmoid_product";
            auto p = ggml_metal_library_get_pipeline(ctx->lib, name);
            if (!p.pipeline) p = ggml_metal_library_compile_pipeline(ctx->lib, name, name, nullptr);
            uint32_t layout[4] = {uint32_t(gate->ne[0]*gate->ne[1]/4), uint32_t(gate->nb[2]/16), 0, 0};
            ggml_metal_encoder_set_pipeline(enc, p);
            ggml_metal_encoder_set_bytes(enc, layout, sizeof(layout), 0);
            ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(gate), 1);
            ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(out->src[0]), 2);
            ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(out), 3);
            ggml_metal_encoder_dispatch_threadgroups(enc, layout[0]/128, gate->ne[2], 1, 128, 1, 1);
            ctx->count_fusions(fusion);
            return n;
        }
"""


def product(sources):
    marker = "    GGML_METAL_FUSION_NONE = 0,"
    sources[HEADER] = replace_once(
        sources[HEADER], marker, marker + "\n    GGML_METAL_FUSION_MP_PRODUCT,"
    )
    marker = "static const std::vector<ggml_metal_fusion> ggml_metal_fusions = {"
    sources[TABLE] = replace_once(
        sources[TABLE],
        marker,
        PRODUCT
        + marker
        + """
    { GGML_METAL_FUSION_MP_PRODUCT, { GGML_OP_UNARY, GGML_OP_UNARY, GGML_OP_MUL },
      {1}, true, mp_product_check },
    { GGML_METAL_FUSION_MP_PRODUCT, { GGML_OP_UNARY, GGML_OP_MUL },
      {}, true, mp_product_check },""",
    )
    marker = "        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_TOPK_MOE) {"
    i = sources[HOST].index(marker, sources[HOST].index("int ggml_metal_op_unary("))
    sources[HOST] = sources[HOST][:i] + PRODUCT_ENCODE + sources[HOST][i:]
    sources[MISC] += (
        "\n" + Path(__file__).with_name("sigmoid_product.metal").read_text()
    )


def patch_sources(original, mode):
    if mode not in ("packed", "staged", "diagnostic"):
        raise ValueError(mode)
    result = previous.patch_sources(
        original, "diagnostic" if mode == "diagnostic" else "packed"
    )
    if mode != "packed":
        stage(result)
        product(result)
    if mode == "diagnostic":
        result[HOST] = replace_once(
            result[HOST],
            PRODUCT_ENCODE,
            PRODUCT_ENCODE.replace(
                "ctx->count_fusions(fusion);",
                r'ctx->count_fusions(fusion); fprintf(stderr, "MPPRODUCT %d %d\n", n, int(ggml_nelements(out)));',
            ),
        )
        marker = "        if (stage) {"
        result[HOST] = replace_once(
            result[HOST],
            marker,
            marker
            + r"""
            fprintf(stderr, "MPSTAGE %d %d %d\n", int(ne21), int(ne00), int(ne01));""",
        )
    return result


if __name__ == "__main__":
    build_variants(("packed", "staged", "diagnostic"), previous.HASHES, patch_sources)
