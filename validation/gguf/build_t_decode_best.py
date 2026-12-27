"""Optional, NOT bit-exact: every accepted gain together, prompt and generation.

expertTile / expertHalfTile: t_expert_best:expertBest / expertBestHalf + matrix-unit checks.
expertBest / expertBestHalf: the same without them, a fair control in the same job.
The tiles act on 2 to 8 tokens only, so the prompt part is the parent's.
"""
import hashlib
from pathlib import Path

from . import build_t_decode_tile as tile
from . import build_t_expert_best as expert
from .build_moe import build_variants

# Staging names a build after this file only, so a change below it must change it.
PARENTS_SHA = "18aa732dc77a"
USED = ("build_t_decode_tile.py", "build_t_expert_best.py", "build_t_expert_half.py", "build_t_expert_int8.py",
        "build_t_prompt_best.py", "build_t_prompt_blocks.py", "build_t_prompt_exact.py", "build_t_prompt_late.py",
        "build_t_prompt_short.py", "build_t_prompt_stage.py", "build_t_prompt_streams.py")


def digest():
    return hashlib.sha256(b"".join(Path(__file__).with_name(f).read_bytes() for f in USED)).hexdigest()[:12]


if PARENTS_SHA != digest():
    raise ImportError("A parent builder changed: update PARENTS_SHA")

MODES = {"expertBest": "expertBest", "expertBestHalf": "expertBestHalf", "expertTile": "expertBest", "expertHalfTile": "expertBestHalf"}
HASHES = {**expert.HASHES, **tile.HASHES}


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = {**raw, **expert.patch_sources({f: raw[f] for f in expert.HASHES}, MODES[mode])}
    return tile.add(src, "tileAttnWide") if mode.endswith("Tile") else src


if __name__ == "__main__":
    build_variants(tuple(MODES), HASHES, patch_sources)
