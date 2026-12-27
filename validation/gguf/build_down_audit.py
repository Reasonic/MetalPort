"""Host-only dispatch census of longGateLaunch. Never qualify timings from this build."""

from collections import Counter

from . import build_long_gate
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_short_q6 import HASHES

MODES = ("control", "auditDown")
PREFIX = "MPTRACE DOWN "

CHECK = """
    bool mp_down_single(int idx) const {
        const ggml_op expected[] = { GGML_OP_MUL_MAT_ID, GGML_OP_MUL };
        return idx >= 1 && idx < n_nodes() &&
            ggml_can_fuse_subgraph_ext(gf, idxs.data()+idx-1, 2, expected, idxs.data()+idx, 1);
    }
"""

# One record per compact producer and another at its actual consumer dispatch.
# Counts are independent. A consumer can be in a different encoder, so record
# immediate adjacency as a separate subset, never infer it from equal counts.
COMPACT = r"""
                    std::fprintf(stderr, "MPTRACE DOWN compact %lld %lld %lld\n",
                        (long long)next_down->ne[0], (long long)next_down->ne[1],
                        (long long)next_down->ne[2]);
"""

CONSUMER = r"""
        const auto * mp_mul = ctx->node(idx);
        if (mp_mul->op == GGML_OP_MUL && mp_mul->src[0] && mp_mul->src[1]) {
            const auto * down = mp_mul->src[0];
            const auto * weight = mp_mul->src[1];
            if (down->op == GGML_OP_MUL_MAT_ID && down->src[1] &&
                    down->src[1]->op == GGML_OP_GLU && down->ne[2] >= 256 &&
                    down->ne[3] == 1 && weight->ne[0] == 1 &&
                    weight->ne[1] == down->ne[1] && weight->ne[2] == down->ne[2] &&
                    weight->ne[3] == 1) {
                const bool fused = fusion && ggml_metal_fusion_get_id(fusion)
                    == GGML_METAL_FUSION_MOE_REDUCE;
                const bool adjacent = idx >= 1 && ctx->node(idx-1) == down;
                const bool single = adjacent && !fusion && ctx->mp_down_single(idx);
                const char * kind = fused ? "reduced" : fusion ? "other" :
                    single ? "single" : adjacent ? "adjacent" : "separate";
                std::fprintf(stderr, "MPTRACE DOWN %s %lld %lld %lld\n", kind,
                    (long long)down->ne[0], (long long)down->ne[1], (long long)down->ne[2]);
            }
        }
"""


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = build_long_gate.patch_sources(raw, "longGateLaunch")
    if mode == "control":
        return src
    marker = "    int n_nodes() const {"
    host = replace_once(src[HOST], marker, CHECK + marker)
    marker = '                    const char * name = "kernel_mp_compact_down";'
    host = replace_once(host, marker, COMPACT + marker)
    marker = "        // MoE output reduction: experts * weights -> weighted sum"
    src[HOST] = replace_once(host, marker, CONSUMER + marker)
    return src


def summary(lines):
    """Return bounded shape histograms only. 'single' still needs alias checks."""
    counts = {}
    for line in lines:
        if not line.startswith(PREFIX):
            continue
        fields = line[len(PREFIX):].split()
        if len(fields) != 4 or fields[0] not in {
            "compact", "reduced", "other", "single", "adjacent", "separate"
        }:
            raise ValueError("Unexpected down diagnostic")
        shape = tuple(map(int, fields[1:]))
        if min(shape) <= 0 or max(shape) > 2**31 - 1 or shape[2] < 256:
            raise ValueError("Unexpected down shape")
        counts.setdefault(shape, Counter())[fields[0]] += 1
    if not any(row["compact"] for row in counts.values()):
        raise ValueError("No compact prompt dispatch observed")
    return [{"shape": list(shape), **row} for shape, row in sorted(counts.items())]


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
