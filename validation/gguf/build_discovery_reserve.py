"""Distinct mechanisms for the verified reference. Never combine the screens."""

from . import build_long_gate, build_long_blocks, build_command_submission
from .build_moe import build_variants, replace_once
from .build_prefill import VEC
from .build_short_q6 import HASHES

MODES = ("control", "proofGraphWalk", "proofAlignedQ8", "proofQueryInputs")


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = build_long_gate.patch_sources(raw, "longGateLaunch")
    if mode == "proofGraphWalk":
        # Omit a host walk only if no command boundary is consumed.
        return build_command_submission.apply(src, "skipwalk")
    if mode == "proofAlignedQ8":
        # One unpack phase supplies two ordered blocks to a tensor multiply.
        return build_long_blocks.extend_q8(src, 64)
    if mode == "proofQueryInputs":
        # Use the same FP16-rounded queries throughout the selected-key loop.
        # Keep both halves in their dot-product representation, avoiding a
        # conversion per selected position. No change to K, V, or mask order.
        s = src[VEC]
        a = s.index("// One sparse mask row")
        b = s.index("// Reuse the same slots", a)
        block = replace_once(s[a:b], "half4 query[Q][2];", "float4 query[Q][2];")
        block = replace_once(block, "= half4(src[tiisg + j*32]);", "= float4(half4(src[tiisg + j*32]));")
        for i in range(2):
            block = replace_once(block, f"float4(query[h][{i}])", f"query[h][{i}]")
        src[VEC] = s[:a] + block + s[b:]
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
