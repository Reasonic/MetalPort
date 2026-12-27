"""Measure cross-operation routing and single-block Q6 reuse on the same request."""

from . import build_joint_experts, build_joint_prompt, build_q6_halves
from .build_engine import shared_sources
from .build_moe import build_variants
from .build_short_q6 import HASHES

MODES = ("control", "routeboth", "q6prompt", "q6verify", "q6both")


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = shared_sources(raw, "q5four")
    if mode.startswith("q6"):
        build_q6_halves.apply(src, "halves2x4")
    if mode == "q6verify":
        return build_joint_experts.apply(src, "save")
    if mode != "control":
        return build_joint_prompt.apply(src, "compact16", short=mode != "q6prompt")
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
