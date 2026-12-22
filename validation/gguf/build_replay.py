"""Reuse four-row recurrent arithmetic when the verifier has pending history."""

from pathlib import Path
from textwrap import indent

from . import build_vector
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_prefill_v2 import DELTA

HASHES = build_vector.HASHES
VARIANTS = (*build_vector.VARIANTS, "parallel")


def patch_sources(raw, mode):
    if mode in build_vector.VARIANTS:
        return build_vector.patch_sources(raw, mode)
    if mode not in ("replay", "parallel"):
        raise ValueError(mode)
    src = build_vector.patch_sources(raw, "packed" if mode == "replay" else "vector")
    src[HOST] = replace_once(
        src[HOST],
        "ne20 == 128 && ne22 >= 32 && op->src[3]->ne[0] == 1 &&",
        "ne20 == 128 && (ne22 >= 32 || op->src[6]) && op->src[3]->ne[0] == 1 &&",
    )
    src[HOST] = replace_once(
        src[HOST], "== 1 && op->src[6] == nullptr ? 4 : 1;", "== 1 ? 4 : 1;"
    )
    body = replace_once(
        src[DELTA],
        "!FC_gated_delta_net_rep && args.ne22 >= 32",
        "(FC_gated_delta_net_rep || args.ne22 >= 32)",
    )
    start = body.index(
        "        for (int t = 0; t < args.ne22;", body.index("constexpr int rows = 4;")
    )
    out = body.index("        device float * final_state", start)
    write = body.index("        FOR_UNROLL", out)
    replay = Path(__file__).with_name("replay.metal").read_text()
    src[DELTA] = (
        body[:start]
        + body[out:write]
        + indent(replay, "        ")
        + body[start:out]
        + "        if (FC_gated_delta_net_rep && args.keep) return;\n"
        + body[write:]
    )
    return src


if __name__ == "__main__":
    build_variants(("packed", "replay", "parallel"), HASHES, patch_sources)
