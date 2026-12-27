"""Keep Q5-only MPP input types out of unrelated BF16 template instantiations."""
from . import build_register_strip as previous
from .build_moe import build_variants
from .build_prefill_v2 import MATMUL

HASHES = previous.HASHES
MODES = ("control", "registerSpecialized")
GUARD = "    if constexpr (is_same<T1, float>::value && is_same<SA, half>::value && is_same<block_q, block_q5_K>::value) {\n"


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = previous.patch_sources(raw, "control" if mode == "control" else "registerStrip")
    if mode == "registerSpecialized":
        s = src[MATMUL]
        a = s.index("    if (is_same<T1, float>::value", s.index("    auto cT = mm.get_destination_cooperative_tensor"))
        b = s.index(previous.checked.original.MARK, a)
        if "metal::execution_simdgroup> reg_op;" not in s[a:b]:
            raise ValueError("No register branch")
        src[MATMUL] = s[:a]+GUARD+s[a:b]+"    }\n"+s[b:]
        dev = previous.checked.DEVICE
        src[dev] = src[dev].replace("registerStrip-compile.txt", "registerSpecialized-compile.txt")
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
