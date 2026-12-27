"""Component trace on top of the final builds. Diagnostic only."""
import hashlib
from pathlib import Path

from . import build_component_trace, build_t_decode_all
from .build_moe import build_variants

PARENT_SHA = "ee6ee9fe4c2e"
if hashlib.sha256(Path(build_t_decode_all.__file__).read_bytes()).hexdigest()[:12] != PARENT_SHA:
    raise ImportError("Parent builder changed: update PARENT_SHA")

HASHES = build_t_decode_all.HASHES
MODES = tuple(m + "Trace" for m in build_t_decode_all.MODES)


def patch_sources(raw, mode):
    return build_component_trace.instrument(build_t_decode_all.patch_sources(raw, mode.removesuffix("Trace")))


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
