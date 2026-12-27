"""Form the verifier's 32-slot route map directly with a SIMD vote."""
from . import build_proof
from .build_decode_rows import MV
from .build_moe import build_variants
from .build_short_q6 import HASHES

MODES = ("control", "routeVote")
OLD = "const uint mask = simd_sum(candidate == expert ? 1u << lane : 0u);"
VOTE = "const uint mask = uint(simd_ballot(candidate == expert).get_mask());"


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = build_proof.patch_sources(raw, "control")
    if mode == "routeVote":
        shader = src[MV]
        if shader.count(OLD) != 2 or OLD not in shader.split("kernel void kernel_mp_joint_glu(")[1].split("\n}")[0]:
            raise ValueError("Unexpected route layout")
        src[MV] = shader.replace(OLD, VOTE)
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
