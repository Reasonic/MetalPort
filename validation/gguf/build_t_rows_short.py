"""Opt-in, NOT bit-exact: prompt pieces of 17 to 256 rows keep llama.cpp's few-row matrix kernels for small weights.

From 17 rows on the stock backend uses its large-tile kernels. An 8192 x 260 weight then makes only a handful of threadgroups, and
the GPU mostly idles: 250 us per layer against 13 us at 16 rows (run 160900). The few-row kernels already work in blocks of 16 rows,
so only the limit changes. Each block reads the weights again, therefore the limit depends on the shape.
shortWide = fastWide + this. Modes ending in Rows add GPU timestamps.
"""
import hashlib
from pathlib import Path

from . import build_t_rows_wide as wide
from .build_moe import build_variants, replace_once

COMMON = "ggml-metal-common.cpp"
MODES = ("shortWide", "shortWideRows")
HASHES = wide.HASHES

LIMIT = """// The most rows for which reading the weights once per 16 rows still beats the large tiles.
static int64_t mp_short_rows(const struct ggml_tensor * op) {
    const ggml_tensor * w = op->src[0];
    const bool plain = w->type == GGML_TYPE_Q8_0 || w->type == GGML_TYPE_BF16 || w->type == GGML_TYPE_F16 || w->type == GGML_TYPE_F32;
    if (!plain || op->op != GGML_OP_MUL_MAT || w->ne[2] != 1 || w->ne[3] != 1) return GGML_METAL_MMA_ROWS_MAX;
    if (w->ne[1] <= 512 && w->ne[0] >= 2048) return w->ne[0] >= 8192 ? 256 : 128;
    if (w->ne[1] <= 2048 && w->ne[0] >= 4096) return 48;
    return w->ne[1] <= 2048 && w->ne[0] >= 512 ? 32 : GGML_METAL_MMA_ROWS_MAX;
}

"""


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = wide.patch_sources(raw, "fastWide" + mode.removeprefix("shortWide"))
    c = src[COMMON] if COMMON in src else raw[COMMON]
    head = "bool ggml_metal_op_mul_mat_use_mma(const struct ggml_tensor * op) {\n"
    c = replace_once(c, head, LIMIT + head)
    src[COMMON] = replace_once(c, "src1->ne[1] <= GGML_METAL_MMA_ROWS_MAX &&", "src1->ne[1] <= mp_short_rows(op) &&")
    return src


def place(rental, mode):
    """The library with decode's release worker, for whole requests."""
    dest = rental.root / f"build-{mode}-{hashlib.sha256(Path(__file__).read_bytes() + Path(wide.__file__).read_bytes()).hexdigest()[:8]}-own"
    if not dest.exists():
        wide.rows.release.build_worker(rental.root / "src", rental.stage("t_rows_short", mode), dest)
    return dest


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
