"""Measure finite-mask compaction and locality independently of attention math."""

from pathlib import Path
from textwrap import indent
from .build_moe import build_variants, replace_once
from .build_prompt_heads import HASHES, patch_sources as heads
from .build_prefill import HOST, VEC
from .build_sparse_v9 import AUX

MODES = ("eight", "rolled", "bits", "bits_rolled", "tile32", "tile64", "tile1")


def apply(src, mode):
    if mode.startswith("bits"):
        anchor = "    // count the finite entries in the slice and keep their positions in registers (single mask read)"
        body = Path(__file__).with_name("packed_index.metal").read_text()
        src[AUX] = replace_once(
            src[AUX],
            anchor,
            "    threadgroup int totals[8];\n" + indent(body, "    ") + anchor,
        )
    if mode.startswith("tile"):
        width = int(mode[4:])
        if width not in (1, 32, 64):
            raise ValueError(mode)
        src[HOST] = replace_once(
            src[HOST],
            "ne02/nqptg*8, (ne01 + 7)/8",
            f"ne02/nqptg*{width}, (ne01 + {width - 1})/{width}",
        )
        src[VEC] = replace_once(src[VEC], "(tgpig[0]/8)*Q", f"(tgpig[0]/{width})*Q")
        src[VEC] = replace_once(
            src[VEC], "tgpig[1]*8 + tgpig[0]%8", f"tgpig[1]*{width} + tgpig[0]%{width}"
        )
    return src


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = heads(raw, "rolled" if mode.endswith("rolled") else "eight")
    return apply(src, mode)


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
