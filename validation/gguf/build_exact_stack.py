"""Stack exact fusions that each missed the single-change screening threshold.

Parent is compactReplay. Every piece keeps its own shape checks and fallback.
Gains from separate screens do not add up, so measure this build directly.
"""
from . import build_compact_replay as parent
from . import build_stream_fold as stream
from . import build_strided_sigmoid as sigmoid
from . import build_verify_gate_fold as gate
from .build_decode_rows import MV
from .build_fusion_v5 import HEADER, NORM, TABLE
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_short_q6 import HASHES

MODES = ("exactStack", "exactStackAudit")
NONE = "    GGML_METAL_FUSION_NONE = 0,"
FUSIONS = "static const std::vector<ggml_metal_fusion> ggml_metal_fusions = {"


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = parent.patch_sources(raw, "compactReplay")
    header, table, host = src[HEADER], src[TABLE], src[HOST]

    mark = "    GGML_METAL_FUSION_MP_GATE,"
    header = replace_once(header, mark, mark + "\n    GGML_METAL_FUSION_MP_VERIFY_GATE,")
    table = replace_once(table, FUSIONS, gate.verifier_check(table) + FUSIONS + gate.PATTERN)
    mark = "        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_MP_GATE) {"
    host = replace_once(host, mark, gate.ENCODE + mark)

    header = replace_once(header, NONE, NONE + "\n    GGML_METAL_FUSION_MP_STRIDED_SIGMOID,"
                          "\n    GGML_METAL_FUSION_MP_STREAM_FOLD,")
    table = replace_once(table, FUSIONS, sigmoid.CHECK + FUSIONS + sigmoid.PATTERN)
    mark = "        if (fusion && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_MP_REPLAY_CONV) {"
    host = replace_once(host, mark, sigmoid.LAUNCH + mark)

    table = replace_once(table, FUSIONS, stream.CHECK + FUSIONS + stream.PATTERN)
    mark = "        // snake activation autofuse: mul -> sin -> sqr -> mul -> add"
    host = replace_once(host, mark, stream.ENCODE + mark)

    src[MV] += gate.kernel(src[MV])
    src[NORM] += sigmoid.SHADER + stream.SHADER
    if mode == "exactStackAudit":
        # Count every matched fusion in the shared bookkeeping, not one marker each.
        mark = "    void count_fusions(const ggml_metal_fusion * fusion) const {"
        host = replace_once(host, mark, mark + """
        if (fusion) std::fprintf(stderr, "MPTRACE FUSION %d %d\\n", int(ggml_metal_fusion_get_id(fusion)), mp_verify_width);""")
    src[HEADER], src[TABLE], src[HOST] = header, table, host
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
