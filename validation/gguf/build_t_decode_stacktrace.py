"""Component trace on top of the stacked builds. Diagnostic only."""
import hashlib
from pathlib import Path

from . import build_component_trace, build_t_decode_stack
from .build_moe import build_variants

PARENT_SHA = "54b5dc7cc8e7"
if hashlib.sha256(Path(build_t_decode_stack.__file__).read_bytes()).hexdigest()[:12] != PARENT_SHA:
    raise ImportError("Parent builder changed: update PARENT_SHA")

HASHES = build_t_decode_stack.HASHES
MODES = tuple(m + "Trace" for m in build_t_decode_stack.MODES)


def patch_sources(raw, mode):
    return build_component_trace.instrument(build_t_decode_stack.patch_sources(raw, mode.removesuffix("Trace")))


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
