"""Pack four verification activations in SIMD consumption order once per Q6_K product."""

from . import build_proof
from .build_decode_rows import MV
from .build_moe import build_variants, replace_once
from .build_prefill import HOST

ALLOC = "ggml-metal.cpp"
HASHES = {
    **build_proof.HASHES,
    ALLOC: "d49a37498738bafdb580b4b3dad537966973909f762f97b96e02e2dad38d2a2a",
}
MODES = ("control", "verifyTraffic", "verifyTrafficAudit")

# The graph allocator and encoder use the same predicate. Only the encoder
# checks the actual selected tile and addresses, after allocation.
SPACE = """
static size_t mp_verify_panel_bytes(const ggml_tensor * op) {
    if (op->op != GGML_OP_MUL_MAT || op->type != GGML_TYPE_F32 || op->view_src ||
        !op->src[0] || !op->src[1] || op->src[2] || op->ne[1] != 4 ||
        !ggml_is_matrix(op) || !ggml_is_contiguous(op)) return 0;
    const auto * w = op->src[0];
    const auto * a = op->src[1];
    if (w->type != GGML_TYPE_Q6_K || a->type != GGML_TYPE_F32 ||
        !ggml_is_matrix(w) || !ggml_is_matrix(a) ||
        !ggml_is_contiguous(w) || !ggml_is_contiguous(a) ||
        a->ne[1] != 4 || w->ne[0] != a->ne[0] || w->ne[1] != op->ne[0] ||
        w->ne[0] < 1024 || w->ne[0] > 16384 || w->ne[0]%512 ||
        w->ne[1] < 8192 || w->ne[1] > 1048576 || w->ne[1]%4 ||
        ggml_prec_get_src(op,1) != GGML_PREC_UNDEFINED ||
        ggml_get_src_scale(op,0) || ggml_get_src_scale(op,1)) return 0;
    return size_t(w->ne[0])*4*sizeof(float);
}
"""

ENCODE = """
    if (nr0 == 2 && nsg == 2 && nr1 == 4 && ne11 == 4 && !args.mp_draft_rows &&
        op->buffer && op->data && op->src[0]->data && op->src[1]->data) {
        const size_t bytes = mp_verify_panel_bytes(op);
        const size_t span = ggml_nbytes(op) + bytes;
        const auto outside = [&](const ggml_tensor * t) {
            const uintptr_t a = uintptr_t(op->data), b = uintptr_t(t->data);
            return a < b ? b-a >= span : a-b >= ggml_nbytes(t);
        };
        if (bytes && outside(op->src[0]) && outside(op->src[1]) &&
            ggml_backend_buft_get_alloc_size(ggml_backend_buffer_get_type(op->buffer), op) >= span) {
            auto scratch = ggml_metal_get_buffer_id(op);
            auto input = ggml_metal_get_buffer_id(op->src[1]);
            if (!(scratch.offs%16) && !(input.offs%4) && scratch.offs <= SIZE_MAX-span) {
                scratch.offs += ggml_nbytes(op);
                auto lookup = [&](const char * name) {
                    auto p = ggml_metal_library_get_pipeline(lib, name);
                    return p.pipeline ? p : ggml_metal_library_compile_pipeline(lib,name,name,nullptr);
                };
                auto pack = lookup("kernel_mp_verify_pack");
                auto product = lookup("kernel_mp_verify_panel");
                if (pack.pipeline && product.pipeline &&
                    ggml_metal_pipeline_max_theads_per_threadgroup(pack) >= 128 &&
                    ggml_metal_pipeline_max_theads_per_threadgroup(product) >= 64) {
                    ggml_metal_encoder_set_pipeline(enc, pack);
                    ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
                    ggml_metal_encoder_set_buffer(enc, input, 1);
                    ggml_metal_encoder_set_buffer(enc, scratch, 2);
                    ggml_metal_encoder_dispatch_threadgroups(enc, ne00/128, 1, 1, 128, 1, 1);
                    ggml_metal_op_concurrency_reset(ctx);
                    ggml_metal_encoder_set_pipeline(enc, product);
                    ggml_metal_encoder_set_bytes(enc, &args, sizeof(args), 0);
                    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op->src[0]), 1);
                    ggml_metal_encoder_set_buffer(enc, scratch, 2);
                    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(op), 3);
                    ggml_metal_encoder_dispatch_threadgroups(enc, ne01/4, 1, 1, 32, 2, 1);
                    return 1;
                }
            }
        }
    }
"""

PREPARE = """
// A slab holds two 256-element superblocks. A lane gets 16 token vectors.
// Transpose the four columns using integers to preserve each FP32 bit pattern.
kernel void kernel_mp_verify_pack(
        constant ggml_metal_kargs_mul_mv & args,
        device const uint * src,
        device uint4 * out,
        uint pos [[thread_position_in_grid]]) {
    const uint lane = pos%32;
    const uint part = (pos/32)%16;
    const uint k = (pos/512)*512 + (lane%2)*256 + (lane/16)*128 +
                   ((lane/2)%8)*4 + (part%4)*32 + part/4;
    const uint pitch = args.ne00;
    out[pos] = uint4(src[k], src[k+pitch], src[k+2*pitch], src[k+3*pitch]);
}

kernel void kernel_mp_verify_panel(
        constant ggml_metal_kargs_mul_mv & args,
        device const char * src0,
        device const float4 * panel,
        device char * dst,
        uint3 tgpig [[threadgroup_position_in_grid]],
        ushort tiisg [[thread_index_in_simdgroup]],
        ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    constexpr int nr0 = 2;
    constexpr int NSG = 2;
    static_assert(QK_K == 256, "Q6_K panel requires paired superblocks");
"""


def kernel(s):
    # Inherit the pinned four-token unpack, multiplication and reduction.
    # Only the single matrix addressing and activation load change.
    a = s.index("void kernel_mul_mv_q6_K_f32_tokens_impl(")
    b = s.index("\n}", a)
    body = s[s.index("    constexpr uint8_t kmask1", a):b]
    start = body.index("    const int r0 =")
    end = body.index("    float4 sumf[nr0]")
    body = body[:start] + """
    const int first_row = (tgpig.x*NSG + sgitg)*nr0;
    device const block_q6_K * x = (device const block_q6_K *)(src0 + first_row*args.nb01);
""" + body[end:]
    body = replace_once(body, "    const short y_offset   = 128*ip + l0;", "")
    start = body.index("        device const float * y = yy")
    end = body.index("        for (short row = 0; row < nr0;", start)
    body = body[:start] + """
        FOR_UNROLL (short j = 0; j < 16; ++j) {
            yl[j] = panel[(i/2)*512 + j*32 + tiisg];
        }
""" + body[end:]
    start = body.index("    device float * dst_f32 =")
    end = body.index(";", start)
    return PREPARE + body[:start] + "    device float * dst_f32 = (device float *)dst" + body[end:] + "\n}\n"


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = build_proof.patch_sources(raw, "control")
    if mode == "control":
        return src
    m = "static size_t ggml_backend_metal_buffer_type_get_alloc_size("
    alloc = replace_once(src[ALLOC], m, SPACE + m)
    m = "    // some operations require additional memory for fleeting data:"
    src[ALLOC] = replace_once(alloc, m, m + "\n    res += mp_verify_panel_bytes(tensor);")
    m = "static int ggml_metal_op_mul_mat_mv("
    host = replace_once(src[HOST], m, SPACE + m)
    start = host.index(m)
    i = host.index("    ggml_metal_encoder_set_pipeline(enc, pipeline);", start)
    launch = ENCODE
    if mode == "verifyTrafficAudit":
        anchor = "                    return 1;"
        launch = replace_once(launch, anchor,
            r'                    std::fprintf(stderr,"MPTRACE VERIFYPANEL %d %d\n",ne00,ne01);'
            + "\n" + anchor)
    src[HOST] = host[:i] + launch + host[i:]
    src[MV] += kernel(src[MV])
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
