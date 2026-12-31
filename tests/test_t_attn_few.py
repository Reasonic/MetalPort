"""The sources of the attention kernel for a few rows. Nothing here uses the GPU."""
import os
from pathlib import Path

import numpy as np
import pytest

from validation.gguf import build_modes, build_t_attn_few as few, build_t_m2_prompt as prompt, build_t_m4_checks as checks

SOURCE = os.environ.get("MP_TEST_METAL_SRC")


@pytest.mark.skipif(not SOURCE, reason="needs the pinned Metal sources")
def test_only_fast_mode_gets_the_kernel():
    raw = {name: (Path(SOURCE) / name).read_text() for mode in ("exactAllRelease", "fastTileChain") for name in build_modes.hashes(mode)}
    fast, exact = build_modes.patch_sources(raw, "fastTileChain"), build_modes.patch_sources(raw, "exactAllRelease")
    assert "if (mp_attn_few(ctx, idx)) return 1;" in fast[few.HOST] and "mp_attn_few" not in exact[few.HOST]
    assert "kernel_mp_attn_part" in fast[few.MATMUL] and "kernel_mp_attn_part" not in exact[few.MATMUL]
    assert all(part in few.CODE for part in ("has_tensor", 'std::strcmp(unit, "1")', '"ATTN"', "op->src[4] || op->src[5]", "k->ne[1] % 32"))


def test_the_parts_fit_into_the_memory_that_stock_keeps_free():
    for rows in range(4, 20):
        assert (rows + 7)//8*16*1040 <= rows*32*(128 + 2)


def test_joined_parts_are_the_whole_softmax():
    r = np.random.default_rng(2)
    s, v = 9*r.standard_normal(1024), r.standard_normal((1024, 4))
    s[:300] = -np.inf
    whole = np.exp(s - s.max())
    parts = []
    for g in range(16):
        top, total, out = -1e30, 0, np.zeros(4)
        for c in range(g*32, 1024, 16*32):
            new = max(top, s[c:c + 32].max())
            keep, p = np.exp(top - new), np.exp(s[c:c + 32] - new)
            top, total, out = new, total*keep + p.sum(), out*keep + p @ v[c:c + 32]
        parts.append((top, total, out))
    top = max(p[0] for p in parts)
    w = [np.exp(p[0] - top) for p in parts]
    assert np.allclose(sum(a*p[2] for a, p in zip(w, parts))/sum(a*p[1] for a, p in zip(w, parts)), whole @ v/whole.sum())


def test_memory_is_ordered_for_the_whole_group():
    """An M2 with macOS 15.7 mixed up rows of the attention kernel with simdgroup_barrier. An M4 Max did not show it."""
    for text in (few.KERNEL, checks.KERNELS, Path(prompt.__file__).read_text()):
        assert "simdgroup_barrier(" not in text
    assert few.KERNEL.count("threadgroup_barrier(") == 7
