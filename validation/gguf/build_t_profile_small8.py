"""Optional, NOT bit-exact: INT8 products also for the 2,048 x 512 and 512 x 2,048 Q8_0 projections of prompts.

build_int8_prompt takes projections with 2,048 inputs and 1,024 outputs or more. The shared expert and the attention
keys and values are smaller, but at 4,096 tokens per piece they are 137 calls of 0.21 ms (run 113924), about twice
the time of their INT8 products. small8: the limits are 512 inputs and 512 outputs, on t_expert_any:expertAny.
"""
from . import build_t_expert_any as any_count
from .build_moe import build_variants, replace_once
from .build_prefill import HOST

MODES = ("small8",)
HASHES = any_count.HASHES


def apply(src):
    old = "w->ne[0] < 2048 || w->ne[0] > 65536 || w->ne[0] % 256 ||\n        w->ne[1] < 1024 || w->ne[1] < w->ne[0]/4 ||"
    return {**src, HOST: replace_once(src[HOST], old, old.replace("w->ne[0] < 2048", "w->ne[0] < 512").replace("w->ne[1] < 1024", "w->ne[1] < 512"))}


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    return apply(any_count.patch_sources(raw, "expertAny"))


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
