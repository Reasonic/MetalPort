"""Compare row count, SIMD group count and matched expert placement separately."""

from .build_expert_banks import WIDE, HASHES, patch_sources
from .build_moe import build_variants

if __name__ == "__main__":
    build_variants(WIDE, HASHES, patch_sources)
