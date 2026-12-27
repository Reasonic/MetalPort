"""EXACT: prompt's staged kernel for few-output projections also in prompt pieces above 3,264 tokens.

mp_slim_fits stops at 128 tiles of 64 outputs x 128 tokens. The Q8_0 8,192 x 260 projection has 160 at 4,096 tokens,
so it falls back to the ordinary kernel there. slimLong raises the limit, on top of t_prompt_more:moreAll.
"""
from . import build_t_prompt_more as more
from .build_moe import build_variants, replace_once

MODES = ("slimLong",)
HASHES = more.HASHES
LIMIT = "*((x->ne[1] + 127)/128) <= 128;"


def apply(src):
    hits = [k for k, v in src.items() if LIMIT in v]
    if len(hits) != 2:
        raise ValueError(hits)
    return {k: replace_once(v, LIMIT, LIMIT.replace("<= 128;", "<= 512;")) if k in hits else v for k, v in src.items()}


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    return apply(more.patch_sources(raw, "moreAll"))


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
