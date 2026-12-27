"""Combine the individually measured recurrent prefetch and early GPU submission."""
from . import build_impact, build_command_submission, build_projection_submit
from .build_moe import build_variants
from .build_short_q6 import HASHES

MODES = ("control", "gateLaunch", "gateEarly")


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = build_impact.patch_sources(raw, "np2pipelinedgate")
    if mode == "gateLaunch":
        return build_projection_submit.apply(src, "np2launch")
    if mode == "gateEarly":
        return build_command_submission.apply(src, "earlycommit")
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
