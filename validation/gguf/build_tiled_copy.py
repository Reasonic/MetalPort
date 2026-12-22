"""Compare two tiled copy schedules in the experimental b13044 verifier."""

from metalport.gguf.build_tiled import COPY, HASHES as TILED, tile_copy
from .build_draft_rows import HASHES as BASE, patch_sources as draft
from .build_moe import build_variants

HASHES = {**BASE, COPY: TILED[COPY]}
MODES = ("baseline", "tile16", "tile32")


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = draft(raw, "draft")
    return src if mode == "baseline" else tile_copy(src, int(mode[4:]), trace=True)


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
