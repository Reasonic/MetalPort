"""Test batched recurrent reductions only inside the prefetched prompt loop."""

from . import build_long_gate, build_delta_broadcast
from .build_moe import build_variants
from .build_short_q6 import HASHES

MODES = ("control", "longRowsLaunch")


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = build_long_gate.patch_sources(raw, "longGateLaunch")
    if mode == "control":
        return src
    key = build_delta_broadcast.DELTA
    shader = src[key]
    begin = shader.index("        float next_decay=", shader.index("if (args.ne22 >= 1024)"))
    end = shader.index("        } else {\n        for (int t = 0; t < args.ne22;", begin)
    body = shader[begin:end]
    if body.count("FOR_UNROLL (short r") != 1 or body.count("simd_sum(") != 2:
        raise ValueError("Unexpected recurrent reduction layout")
    src[key] = shader[:begin] + build_delta_broadcast.transform(body, "parallelrows") + shader[end:]
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
