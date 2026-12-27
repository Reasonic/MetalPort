"""Combine individually measured prompt IQ4 metadata and short Q6 token reuse."""

from . import build_expert_scale_stream, build_q6_token_halves
from .build_moe import build_variants
from .build_short_q6 import HASHES

MODES = ("control", "tokenScale")


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    if mode == "control":
        return build_q6_token_halves.patch_sources(raw, "control")
    src = build_q6_token_halves.patch_sources(raw, "tokenhalf4")
    return build_expert_scale_stream.apply(src, "iq4scale8")


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
