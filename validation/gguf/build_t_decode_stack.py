"""Optional: matrix-unit verification on top of the prompt agent's stacks. Not bit-exact.

shortTile: exact folds of small steps (t_prompt_short:shortAll) + dense tiles + attention tile.
bestTile: the same on t_prompt_best:bestPrompt, so prompt and generation gains together.
shortExact / bestPrompt are the parents, for a fair control in the same job.
"""
import hashlib
from pathlib import Path

from . import build_t_decode_tile as tile
from . import build_t_prompt_best as best
from . import build_t_prompt_short as short
from .build_moe import build_variants

# Staging names a build after this file only, so a change below it must change it.
PARENTS_SHA = "923ae8db2e96"
FILES = [Path(tile.__file__), *sorted(Path(__file__).parent.glob("build_t_prompt_*.py"))]
USED = {"build_t_prompt_best.py", "build_t_prompt_blocks.py", "build_t_prompt_exact.py", "build_t_prompt_late.py",
        "build_t_prompt_short.py", "build_t_prompt_stage.py", "build_t_prompt_streams.py", "build_t_decode_tile.py"}


def digest():
    return hashlib.sha256(b"".join(f.read_bytes() for f in FILES if f.name in USED)).hexdigest()[:12]


if PARENTS_SHA != digest():
    raise ImportError("A parent builder changed: update PARENTS_SHA")

TILES = "tileAttnWide"
MODES = ("shortExact", "bestPrompt", "shortTile", "bestTile")
HASHES = {**best.HASHES, **short.HASHES, **tile.HASHES}


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    if mode.startswith("short"):
        src = {**raw, **short.patch_sources({f: raw[f] for f in short.HASHES}, "shortAll")}
    else:
        src = {**raw, **best.patch_sources({f: raw[f] for f in best.HASHES}, "bestPrompt")}
    return tile.add(src, TILES) if mode.endswith("Tile") else src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
