"""Diagnosis only: prompt's schedule check per dispatch (build_t_prompt_order) on build_t_exact_prompt's kernels.

orderPrompt: freeze A's finalExactChain with the attention and delta net kernels. orderAll: with the index kernel too.
"""
from . import build_t_exact_prompt as exact
from . import build_t_prompt_order as order
from .build_moe import build_variants

BASES = {"orderPrompt": "exactPromptRelease", "orderAll": "exactAllRelease"}
MODES, HASHES = tuple(BASES), order.HASHES


def patch_sources(raw, mode):
    return order.apply(exact.patch_sources(raw, BASES[mode]))


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
