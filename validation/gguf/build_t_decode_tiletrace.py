"""Component trace on top of the matrix-unit verification builds. Diagnostic only."""
import hashlib
from pathlib import Path

from . import build_component_trace, build_t_decode_tile
from .build_moe import build_variants
from .build_short_q6 import HASHES

PARENT_SHA = "bea499d43594"
if hashlib.sha256(Path(build_t_decode_tile.__file__).read_bytes()).hexdigest()[:12] != PARENT_SHA:
    raise ImportError("Parent builder changed: update PARENT_SHA")

MODES = tuple(m + "Trace" for m in build_t_decode_tile.MODES)


def patch_sources(raw, mode):
    return build_component_trace.instrument(build_t_decode_tile.patch_sources(raw, mode.removesuffix("Trace")))


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
