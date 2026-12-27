"""Optional, NOT bit-exact, off by default: profile's prompt changes on top of t_expert_any:expertAny.

final: window attention that loads into registers (build_t_profile_direct, as accurate as today's window kernel), INT8
residual streams with the two harmful roundings repaired (build_t_profile_fine8:fine8), INT8 also for the 2,048 x 512 and
512 x 2,048 projections (build_t_profile_small8).
final12: the same with the gate's products in half precision (mix12). directFine: without small8.
"""
from . import build_t_profile_direct as direct
from . import build_t_profile_fine8 as fine
from . import build_t_profile_small8 as small
from .build_moe import build_variants

PARTS = {"final": ("fine8", True), "final12": ("mix12", True), "directFine": ("fine8", False)}
MODES = tuple(m + a for m in PARTS for a in ("", "Audit"))
HASHES = fine.HASHES


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    audit = mode.endswith("Audit")
    streams, narrow = PARTS[mode.removesuffix("Audit")]
    src = direct.apply(fine.patch_sources(raw, streams + ("Audit" if audit else "")), audit)
    return small.apply(src) if narrow else src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
