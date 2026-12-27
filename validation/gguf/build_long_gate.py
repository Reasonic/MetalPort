"""Limit recurrent prefetch to long prompt tiles and preserve the short path."""
from . import build_projection_submit, build_delta_broadcast
from .build_moe import build_variants
from .build_short_q6 import HASHES

MODES = ("control", "longGateLaunch")


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = build_projection_submit.patch_sources(raw, "np2launch")
    if mode == "control":
        return src
    name = build_delta_broadcast.DELTA
    shader = src[name]
    marker = "        for (int t = 0; t < args.ne22; ++t) {"
    if shader.count(marker) != 1:
        raise ValueError("Expected one recurrent loop")
    first = shader.index(marker)
    last = shader.index("        if (FC_gated_delta_net_rep && args.keep)", first)
    body = shader[first:last]
    prefetched = build_delta_broadcast.transform(body, "pipelinedgate")
    # The condition is uniform across the grid. Only long prompts amortize
    # the speculative parameter loads. Keep the state update and store shared.
    src[name] = (shader[:first] + "        if (args.ne22 >= 1024) {\n" +
                 prefetched + "        } else {\n" + body +
                 "        }\n" + shader[last:])
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
