"""Measure Q6 lane order with two-row tiles and shared expert routing."""

from . import build_expert_scale_stream, build_joint_prompt, build_q6_neighbors
from . import build_q6_token_halves, build_route_tail
from .build_moe import build_variants
from .build_short_q6 import HASHES

MODES = ("control", "halfPlan2", "neighborPlan2", "neighborPrompt2")


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    if mode == "control":
        return build_q6_token_halves.patch_sources(raw, mode)
    if mode == "halfPlan2":
        src = build_q6_token_halves.patch_sources(raw, "tokenhalf2")
    else:
        src = build_q6_neighbors.patch_sources(raw, "neighborPair2")
    build_expert_scale_stream.apply(src, "iq4scale8")
    build_joint_prompt.apply(src, "compact16", short=mode != "neighborPrompt2")
    return build_route_tail.apply(src, "routelate")


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
