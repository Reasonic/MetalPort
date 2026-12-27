"""Optional, NOT bit-exact, off by default: decode's frozen final builds with the faster prompt of t_profile.

fastTile / fastHead: t_decode_final's finalTile / finalHead, plus
  build_t_profile_direct        window attention that loads keys and values into matrix registers, as accurate as before
  build_t_profile_fine8:mix12   residual streams multiplied in INT8 by the projection and read as 12 bits by the mix
fastTileDirect: only the first of the two. Chain adds cycle's queued draft steps and needs its worker.
Both changes need 256 (attention) or 1,024 (streams) tokens in a batch, so draft checks are untouched.
"""
import hashlib
from pathlib import Path

from . import build_t_decode_final as final
from . import build_t_profile_direct as direct
from . import build_t_profile_fine8 as fine
from . import build_t_profile_stream8 as stream
from .build_moe import build_variants

# Staging names a build after this file only, so a change below it must change it.
PARENTS_SHA = "572ee6965573"
USED = ("build_t_decode_final.py", "build_t_profile_direct.py", "build_t_profile_fine8.py", "build_t_profile_stream8.py")


def digest():
    return hashlib.sha256(b"".join(Path(__file__).with_name(f).read_bytes() for f in USED)).hexdigest()[:12]


if PARENTS_SHA != digest():
    raise ImportError("A parent builder changed: update PARENTS_SHA")

BASES = {"fastTile": ("finalTile", True), "fastHead": ("finalHead", True), "fastTileDirect": ("finalTile", False)}
MODES = tuple(m + c + a for m in BASES for c in ("", "Chain") for a in ("", "Audit"))
HASHES = {**final.HASHES, **fine.HASHES, **direct.HASHES}


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    audit = mode.endswith("Audit")
    mode = mode.removesuffix("Audit")
    chain = "Chain" if mode.endswith("Chain") else ""
    base, streams = BASES[mode.removesuffix("Chain")]
    src = final.patch_sources(raw, base + chain)
    if streams:
        src = fine.apply(stream.apply(src, False, audit), False)
    return direct.apply(src, audit)


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
