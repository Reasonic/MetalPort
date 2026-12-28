"""Optional, NOT bit-exact: the residual streams of a prompt are kept in 16 bits between layers. On top of fastTileChain.

Every layer adds its output to four residual streams and writes them back, 134 MB of FP32 for 4,096 tokens, and the next
layer reads them again. rows16 stores 16-bit integers and one scale per token and stream, the row's largest value / 32767.
The copy for the next block is still computed from the FP32 sum, before the rounding.

Why integers and not half: rounding adds up over the layers. After 80 updates of made-up streams the rms error is 0.02%
with integers, 0.13% with half and 1.1% with bfloat16. With a few channels 300 times larger than the rest it is 0.23%,
0.18% and 1.4%, and 0.41% for the 12-bit block input this build already uses. So integers stay below that input in every
case tried. Real streams still need the perplexity test.

A row is only stored in 16 bits if its two readers are known: the norm in the same kernel, and one later residual
update in the same encoder that will run fused and reads this format. Every other reader keeps FP32: the last layer,
short batches, captured outputs, and every graph whose streams are read elsewhere.
Layout: the integers at the start of the tensor's own buffer, the row scales behind them.
"""
import hashlib
from pathlib import Path

from . import build_t_decode_release as release
from .build_fusion_v5 import NORM
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_t_prompt_streams import clone

HASHES = release.HASHES
MODES = ("rows16", "rows16Audit")

MEMBERS = """    std::vector<const ggml_tensor *> mp_rows16;   // residual streams stored as 16-bit integers with a scale per row
"""
PLAN = r"""
static size_t mp_rows16_scales(const ggml_tensor * t) { return GGML_PAD(size_t(ggml_nelements(t))*2, 256); }
static bool mp_rows16_plan(ggml_metal_op_t ctx, int idx) {
    const auto * out = ctx->node(idx);
    const auto root = [](const ggml_tensor * t) { return t && t->view_src ? t->view_src : t; };
    if (!ctx->use_fusion() || out->view_src || (out->flags & GGML_TENSOR_FLAG_OUTPUT) || out->ne[1] != 4 || out->ne[2] < 1024 || out->ne[3] != 1 ||
        !ggml_is_contiguous(out) || mp_rows16_scales(out) + size_t(ggml_nrows(out))*4 > ggml_nbytes(out) || ctx->mp_readers(idx) != 2) return false;
    for (int j = idx + 3; j < std::min(ctx->n_nodes() - 2, idx + 200); ++j) {
        const auto * t = ctx->node(j);
        if (t->op == GGML_OP_RESHAPE || t->op == GGML_OP_VIEW || t->op == GGML_OP_PERMUTE || t->op == GGML_OP_TRANSPOSE) continue;
        bool reads = false;
        for (int s = 0; s < GGML_MAX_SRC; ++s) reads |= t->src[s] && root(t->src[s]) == out;
        if (!reads) continue;
        // The first reader after the norm must be the next update, with the streams as its second input only.
        if (t->op != GGML_OP_DSV4_HC_POST || root(t->src[1]) != out || root(t->src[0]) == out || root(t->src[2]) == out || t->src[1]->view_offs ||
            !ggml_is_contiguous(t->src[1]) || !ggml_are_same_shape(t, out)) return false;
        int n = 1;
        const auto * fusion = ctx->can_fuse(j, GGML_METAL_FUSION_FULL, &n);
        if (!fusion || ggml_metal_fusion_get_id(fusion) != GGML_METAL_FUSION_MP_RESIDUAL) return false;
        for (const char * name : {"kernel_mp_residual_norm", "kernel_mp_rows16_eight_out", "kernel_mp_rows16_open_eight_out", "kernel_mp_rows16_eight_both", "kernel_mp_rows16_open_eight_both",
                "kernel_mp_rows16_eight_in", "kernel_mp_rows16_open_eight_in", "kernel_mp_rows16_norm_in", "kernel_mp_rows16_open_in"}) {
            auto p = mp_late_pipeline(ctx, name);
            if (!p.pipeline || out->ne[0]/4 > ggml_metal_pipeline_max_theads_per_threadgroup(p)) return false;
        }
        ctx->mp_rows16.push_back(out);
        @TRACE@
        return true;
    }
    return false;
}
"""
READ = """    const auto * mp_from = update->src[1]->view_src ? update->src[1]->view_src : update->src[1];
    const bool mp_in16 = streams == 4 && ctx->mp_has(ctx->mp_rows16, mp_from);
    if (mp_in16) {
        auto scales = ggml_metal_get_buffer_id(mp_from);
        scales.offs += mp_rows16_scales(mp_from);
        ggml_metal_encoder_set_pipeline(enc, mp_late_pipeline(ctx, open ? "kernel_mp_rows16_open_in" : "kernel_mp_rows16_norm_in"));
        ggml_metal_encoder_set_buffer(enc, scales, 12);
    }
"""
PICK = """        const bool mp_out16 = mp_rows16_plan(ctx, idx);
        if (mp_out16) {
            auto scales = ggml_metal_get_buffer_id(update);
            scales.offs += mp_rows16_scales(update);
            ggml_metal_encoder_set_buffer(enc, scales, 13);
        }
        if (mp_in16 || mp_out16) {
            const char * name = mp_in16 && mp_out16 ? (open ? "kernel_mp_rows16_open_eight_both" : "kernel_mp_rows16_eight_both") :
                mp_in16 ? (open ? "kernel_mp_rows16_open_eight_in" : "kernel_mp_rows16_eight_in") : (open ? "kernel_mp_rows16_open_eight_out" : "kernel_mp_rows16_eight_out");
            ggml_metal_encoder_set_pipeline(enc, mp_late_pipeline(ctx, name));
        }
"""
LAST = "        uint row [[threadgroup_position_in_grid]],"
IN = (("device const float4 * residual,", "device const short4 * residual,"),
      (LAST, "        device const float * from [[buffer(12)]],\n" + LAST),
      ("+ residual[pos];\n    ", "+ float4(residual[pos])*from[row];\n    "))
FOUR = ("const float4 value = streams == 1 ? x[pos] + residual[pos] :\n        ", "const float4 value = ")   # one stream never gets here
WRITE = """    // One step is 1/32767 of the largest value of the row.
    const float top = simd_max(lane < width/32 ? tops[lane] : 0.0f);
    const float unit = top > 1e-30f ? top/32767 : 1;
    updated[pos] = short4(clamp(rint(value/unit), -32767.f, 32767.f));
    if (col == 0) to[row] = unit;
"""
OUT = (("device float4 * updated,", "device short4 * updated,"),
       (LAST, "        device float * to [[buffer(13)]],\n" + LAST),
       ("    updated[pos] = value;\n", ""),
       ("peaks[32];\n", "peaks[32], tops[32];\n    const float4 whole = abs(value);\n"
        "    const float most = simd_max(max(max(whole.x, whole.y), max(whole.z, whole.w)));\n    if (lane == 0) tops[group] = most;\n"),
       ("    const float scale = 1.0f/sqrt(total/(4*width) + eps);\n", "    const float scale = 1.0f/sqrt(total/(4*width) + eps);\n" + WRITE))


def kernels(norm):
    """Four base kernels that read 16 bits, and the two with an INT8 copy also writing them."""
    out = ""
    for base, name, four in (("kernel_mp_residual_norm", "norm", True), ("kernel_mp_residual_open", "open", False),
                             ("kernel_mp_residual_eight", "eight", True), ("kernel_mp_residual_open_eight", "open_eight", False)):
        new = f"kernel_mp_rows16_{name}_"
        reads = clone(norm, base, new + "in", ((FOUR,) if four else ()) + IN)
        out += reads
        if "eight" in name:
            out += clone(reads, new + "in", new + "both", OUT) + clone(norm, base, new + "out", OUT)
    return out


def apply(src, audit=False):
    h = src[HOST]
    anchor = "    std::vector<const ggml_tensor *> mp_late; "
    h = replace_once(h, anchor, MEMBERS + anchor)
    trace = r'std::fprintf(stderr, "MPTRACE ROWS16 %d %d\n", int(out->ne[0]), int(out->ne[2]));' if audit else ""
    mark = "static bool mp_eight_plan(ggml_metal_op_t ctx, int idx);\n"
    h = replace_once(h, mark, mark + PLAN.replace("@TRACE@", trace))
    mark = "    if (streams == 4 && mp_eight_plan(ctx, idx)) {\n"
    h = replace_once(h, mark, READ + mark)
    mark = "        low.offs += ctx->mp_eights.back().low();\n        ggml_metal_encoder_set_buffer(enc, low, 11);\n"
    h = replace_once(h, mark, mark + PICK)
    return {**src, HOST: h, NORM: src[NORM] + kernels(src[NORM])}


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    return apply(release.patch_sources(raw, "fastTileChain"), mode.endswith("Audit"))


def place(rental, mode):
    """Library and freeze A's worker in one folder, under a name of its own."""
    lib = rental.root / f"build-{mode}-{hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:8]}-library"
    dest = lib.with_name(lib.name.replace("-library", "-own"))
    if not dest.exists():
        if not lib.exists():
            rental.stage(Path(__file__).stem.removeprefix("build_"), mode).rename(lib)
        release.build_worker(rental.root / "src", lib, dest)
    return dest


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
