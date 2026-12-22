"""Combine exact four-token SwiGLU and packed prompt attention experiments."""

from .build_gate_rows import HASHES, patch_sources as gates
from .build_attention_index import apply as index
from .build_moe import build_variants
from .build_prefill import HOST

MODES = ("eight", "selected")
GATE = "interleave2"
ATTENTION = "tile32"

TRACE = r"""
        if (use_sparse && nqptg == 8 && std::getenv("MP_TRACE_VERIFY")) {
            std::fprintf(stderr, "MP_PROMPT_HEADS %d %d %d %d %d %d\n",
                         ne01, ne11, ne02, ne12, n_kv_max_sparse, int(mp_packed));
        }
"""


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = gates(raw, GATE if mode == "selected" else "eight")
    if mode == "selected":
        index(src, ATTENTION)
    anchor = "        const int32_t ns10 = nb11_attn/nb10_attn;"
    start = src[HOST].index(
        anchor, src[HOST].index("        const bool mp_packed = use_sparse")
    )
    src[HOST] = src[HOST][:start] + TRACE + src[HOST][start:]
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
