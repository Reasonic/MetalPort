"""Try independent key and value schedules on the eight-head sparse path."""

from textwrap import indent

from . import build_stage_v10 as staged
from .build_moe import build_variants, replace_once
from .build_prefill import VEC

MODES = ("staged", "k2v8", "k8v2", "k2v2", "full", "queries")
HASHES = staged.previous.HASHES


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    s = staged.patch_sources(raw, "staged")
    if mode == "staged":
        return s
    body = s[VEC]
    start = body.index("// One sparse mask row")
    end = body.index("// Reuse the same slots", start)
    path = body[start:end]
    if mode == "queries":
        # Round exactly as before, then keep the converted queries in registers.
        path = replace_once(path, "half4 query[Q][2];", "float4 query[Q][2];")
        path = replace_once(
            path, "= half4(src[tiisg + j*32]);", "= float4(half4(src[tiisg + j*32]));"
        )
    else:
        for which, width in (("kpos", mode[1]), ("vpos", mode[3])):
            index = path.index("simd_shuffle(" + which + ", col)")
            first = path.rindex("#pragma unroll 4", 0, index)
            stop = path.index("\n                    }", index) + len(
                "\n                    }"
            )
            loop = path[first:stop]
            if mode == "full":
                # Keep the bounded loop for a partial block. The input pass
                # compacts entries, so a full block has no padding.
                fixed = replace_once(loop, "col < count", "col < 32")
                new = (
                    "if (count == 32) {\n"
                    + indent(" " * 20 + fixed, "    ")
                    + "\n                    } else {\n"
                    + indent(" " * 20 + loop, "    ")
                    + "\n                    }"
                )
            else:
                new = replace_once(loop, "#pragma unroll 4", "#pragma unroll " + width)
            path = replace_once(path, loop, new)
    s[VEC] = body[:start] + path + body[end:]
    return s


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
