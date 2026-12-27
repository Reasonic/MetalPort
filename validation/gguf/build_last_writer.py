"""Check input hazards against only prior writers, starting with the newest."""
from . import build_proof
from .build_moe import build_variants, replace_once

COMMON = "ggml-metal-common.cpp"
HASHES = {**build_proof.HASHES, COMMON: "b556954e9745a12b3581ac7557d49072a753c250bd15294dfbaa65cfbd868516"}
MODES = ("control", "lastWriter")
LINK = """
    if (mr.pt == MEM_RANGE_TYPE_DST) {
        mr.prev_writer = mrs->writers;
        mrs->writers = mrs->ranges.size()+1;
    }
"""
CHECK = """
    // Index plus one survives vector growth. Debug keeps original order.
    if (mr.pt == MEM_RANGE_TYPE_SRC && mrs->debug == 0) {
        for (size_t next = mrs->writers; next;) {
            const auto & dst = mrs->ranges[next-1];
            if (mr.pb == dst.pb && mr.p0 < dst.p1 && mr.p1 >= dst.p0) return false;
            next = dst.prev_writer;
        }
        return true;
    }
"""


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = build_proof.patch_sources(raw, "control")
    if mode == "control":
        return src
    s = src[COMMON]
    for anchor, extra in (
        ("    ggml_mem_range_type pt;", "\n    size_t prev_writer = 0;"),
        ("    std::vector<ggml_mem_range> ranges;", "\n    size_t writers = 0;"),
        ("    mrs->ranges.clear();", "\n    mrs->writers = 0;"),
        ("static bool ggml_mem_ranges_add(ggml_mem_ranges_t mrs, ggml_mem_range mr) {", LINK),
        ("static bool ggml_mem_ranges_check(ggml_mem_ranges_t mrs, ggml_mem_range mr) {", CHECK),
    ):
        s = replace_once(s, anchor, anchor + extra)
    if s.count("mrs->ranges.push_back(") != 1 or "mr.p0 < cmp.p1 && mr.p1 >= cmp.p0" not in s:
        raise ValueError("Unexpected original hazard logic")
    src[COMMON] = s
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
