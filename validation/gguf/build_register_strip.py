"""One legal MPP group per register panel. Retain the 128-thread host grid."""
from . import build_register_check as checked
from .build_moe import build_variants, replace_once
from .build_prefill_v2 import MATMUL

HASHES = checked.HASHES
MODES = ("control", "registerStrip")


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = checked.patch_sources(raw, "control" if mode == "control" else "registerCheck")
    if mode == "control":
        return src
    s = src[MATMUL]
    a = s.index("        mpp::tensor_ops::matmul2d<", s.index("ra+NRA <= M && rb+NRB <= N"))
    b = s.index(checked.original.MARK, a)
    branch = s[a:b]
    for old, new in (
        ("NRB, NRA, 64,", "NRB, 16, 64,"),
        ("execution_simdgroups<N_MM_SIMD_GROUP_X * N_MM_SIMD_GROUP_Y>> reg_op;", "metal::execution_simdgroup> reg_op;"),
        ("if (rhs.get_capacity()*NUM_THREADS == NRA*64) {", "{\n        const int strip = int(sgitg)*16;"),
        ("out_row = ra + int(coord[1])", "out_row = ra + strip + int(coord[1])"),
        ("uint64_t(rb)*M + ra,", "uint64_t(rb)*M + ra + strip,"),
        ("(NRA, NRB), array", "(16, NRB), array"),
    ):
        branch = replace_once(branch, old, new)
    src[MATMUL] = s[:a] + branch + s[b:]
    src[checked.DEVICE] = src[checked.DEVICE].replace("registerCheck-compile.txt", "registerStrip-compile.txt")
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
