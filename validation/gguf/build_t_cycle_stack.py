"""Chained drafting (build_t_cycle_chain.py) on top of prompt's best exact build. The worker is the same.

chainMore: t_prompt_more:moreAll + chain, exact. Decode's build_t_decode_all.py does the same for the optional builds.
A build is named after this file, so rebuild it by hand (or use t_cycle_job.py) when a parent changes.
"""
from . import build_t_cycle_chain as chain
from . import build_t_prompt_more as more
from .build_moe import build_variants

PARENTS = {"chainMore": (more, "moreAll")}
MODES = tuple(PARENTS)
HASHES = {**chain.HASHES, **more.HASHES}


def patch_sources(raw, mode):
    if mode not in PARENTS:
        raise ValueError(mode)
    parent, name = PARENTS[mode]
    return chain.apply({**raw, **parent.patch_sources({f: raw[f] for f in parent.HASHES}, name)})


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
