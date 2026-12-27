"""Time Q6 and IQ4 reuse with independent prompt and verifier route plans."""

from . import build_joint_experts, build_joint_prompt, build_route_tail, build_token_scale
from .build_moe import build_variants
from .build_short_q6 import HASHES

MODES = ("control", "tokenPrompt", "tokenVerify", "tokenPlan")


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    if mode == "control":
        return build_token_scale.patch_sources(raw, mode)
    src = build_token_scale.patch_sources(raw, "tokenScale")
    if mode == "tokenVerify":
        return build_joint_experts.apply(src, "save")
    # The compact gate is generated from the existing expert pair. Apply IQ4
    # streaming first so both compact and fallback dispatches get that change.
    build_joint_prompt.apply(src, "compact16", short=mode == "tokenPlan")
    return build_route_tail.apply(src, "routelate")


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
