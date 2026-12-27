"""Optional, NOT bit-exact: every prompt gain together.

bestPrompt: windowInt8 (window attention and INT8 projections), the exact prompt changes and the two block kernels.
bestFloat: the same without INT8, on windowAttention.
bestHalf: bestPrompt with the normalized streams in half precision (build_t_prompt_streams).
Each piece keeps its own checks and falls back to the ordinary kernels. Never compare with score hashes.
"""
from . import build_t_prompt_blocks as blocks
from . import build_t_prompt_exact as exact
from . import build_t_prompt_late as late
from . import build_t_prompt_short as short
from . import build_t_prompt_stage as stage
from . import build_t_prompt_streams as streams
from . import build_window_attention as window
from .build_moe import build_variants

BASES = {"bestPrompt": "windowInt8", "bestFloat": "windowAttention", "bestHalf": "windowInt8"}
MODES = tuple(m + a for m in BASES for a in ("", "Audit"))
HASHES = {**window.HASHES, **exact.HASHES}


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    audit, name = mode.endswith("Audit"), mode.removesuffix("Audit")
    src = {**raw, **window.patch_sources({f: raw[f] for f in window.HASHES}, BASES[name] + ("Audit" if audit else ""))}
    exact.slim(src, True, audit)
    late.apply(src, late.PARTS, audit)
    stage.apply(src, ("fastColumns",), audit)
    short.apply(src, short.PARTS, audit)
    blocks.apply(src, blocks.PARTS, audit)
    return streams.apply(src, streams.PARTS if name == "bestHalf" else (), audit)


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
