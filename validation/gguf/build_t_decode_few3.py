"""build_t_decode_few2 up to 640 rows instead of 1,023. Exact.

Run 165619: the small tiles save 8 ms at 512 tokens and lose 5 to 7 ms at 1,000, where the ordinary kernel fills the chip.
Same modes as build_t_decode_few.
"""
import hashlib
from pathlib import Path

from . import build_draft_gate as gate
from . import build_t_decode_few as few
from . import build_t_decode_few2 as few2
from . import build_t_decode_quick as quick
from . import build_t_decode_release as release
from .build_moe import build_variants, replace_once

FEW2_SHA = "650cfba569e9"
if hashlib.sha256(Path(few2.__file__).read_bytes()).hexdigest()[:12] != FEW2_SHA:
    raise ImportError("Parent builder changed: update FEW2_SHA")
MODES, HASHES, TENSOR, HOST = few2.MODES, few2.HASHES, few2.TENSOR, few2.HOST


def patch_sources(raw, mode):
    result = few2.patch_sources(raw, mode)
    result[HOST] = replace_once(result[HOST], "x->ne[1] < 17 || x->ne[1] > 1023 ||", "x->ne[1] < 17 || x->ne[1] > 640 ||")
    return result


def place(rental, mode):
    """The library once per base, then the release worker or the quick one."""
    name, kind = few.split(mode)
    stage = name if kind == "Quick" else mode
    tag = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:8]
    lib = rental.root / f"build-{stage}-{tag}-library"
    if not lib.exists():
        rental.stage(Path(__file__).stem.removeprefix("build_"), stage).rename(lib)
    dest = rental.root / f"build-{mode}-{tag}-own"
    if not dest.exists():
        if kind == "Quick":
            text, keep = quick.worker_sources((rental.root / "src").resolve()), gate.sources
            gate.sources = lambda _: text
            try:
                gate.build(rental.root / "src", lib, dest, mode)
            finally:
                gate.sources = keep
        else:
            release.build_worker(rental.root / "src", lib, dest)
    return dest


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
