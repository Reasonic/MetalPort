"""Fetch the hidden branch during its Q6 projection, before waiting on its gates."""
from . import build_proof
from .build_moe import build_variants, replace_once
from .build_prefill_v2 import MATMUL
from .build_short_q6 import HASHES

MODES = ("control", "hideSkip")
FETCH = """        float4 skip_tile[batch/8];
        FOR_UNROLL (int i = 0; i < batch/8; ++i) {
            const int t = start + i*8 + lane/16;
            if (t < count) {
                const ulong offset = (ulong(t)*dims.w + h)*(width/4) + column/4 + lane%16;
                skip_tile[i] = hidden[offset];
            }
        }
"""


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = build_proof.patch_sources(raw, "control")
    if mode == "hideSkip":
        s = src[MATMUL]
        a = s.index("kernel void kernel_mp_gated_projection(")
        b = s.index("\n}", a)
        body = replace_once(s[a:b], "fma(hidden[offset], prob, mixed[i])", "fma(skip_tile[i], prob, mixed[i])")
        offset = "                const ulong offset = (ulong(t)*dims.w + h)*(width/4) + column/4 + lane%16;\n"
        body = replace_once(body, offset, "")
        anchor = "        for (int k = 0; k < kdim; k += 32) {"
        src[MATMUL] = s[:a]+replace_once(body, anchor, FETCH + anchor)+s[b:]
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
