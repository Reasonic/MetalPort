import os
from pathlib import Path

import numpy as np
import pytest

from validation.gguf import build_t_expert_any as any_count
from validation.gguf import build_t_profile_best as best
from validation.gguf import build_t_profile_direct as direct
from validation.gguf import build_t_profile_fine8 as fine
from validation.gguf import build_t_profile_gate as gate

needs_sources = pytest.mark.skipif("MP_TEST_METAL_SRC" not in os.environ, reason="needs the pinned Metal sources")


def sources(build):
    src = Path(os.environ["MP_TEST_METAL_SRC"])
    return {name: (src / name).read_text() for name in build.HASHES}


@needs_sources
@pytest.mark.parametrize("build,mode", [(b, m) for b in (best, direct, fine, gate) for m in b.MODES])
def test_every_mode_patches_and_only_audits_print(build, mode):
    out = build.patch_sources(sources(build), mode)
    host = out[direct.HOST]
    assert ("MPTRACE EIGHT" in host or "MPTRACE DIRECT" in host) == mode.endswith("Audit")


@needs_sources
def test_old_window_kernel_stays_for_the_rest():
    out = direct.patch_sources(sources(direct), "direct")
    base = any_count.patch_sources(sources(direct), "expertAny")
    assert out[direct.MATMUL].startswith(base[direct.MATMUL])
    assert out[direct.HOST].count('get("kernel_mp_window_direct")') == 1 and "main = old;" in out[direct.HOST]


def test_direct_kernel_stops_inside_a_partial_step():
    # The end mark is written only at the first tile after the list, so a partial step must be the last.
    assert "if (blocks < S) break;" in direct.KERNEL


@pytest.mark.parametrize("keys,stride", [(1, 4096), (31, 4096), (32, 4096), (256, 4096), (257, 4096), (2100, 4096), (4096, 4096), (4090, 4096)])
def test_direct_kernel_visits_every_listed_row_once(keys, stride):
    rows = np.full(stride, 7777)                      # leftovers of an earlier step
    rows[:keys] = np.arange(keys)
    rows[keys:min((keys + 31)//32*32 + 1, stride)] = -1
    seen, base = [], 0
    while base < stride and rows[base] >= 0:
        blocks = 1
        while blocks < 8 and base + blocks*32 < stride and rows[base + blocks*32] >= 0:
            blocks += 1
        seen += [r for r in rows[base:base + blocks*32] if r >= 0]
        if blocks < 8:
            break
        base += 256
    assert seen == list(range(keys))


def test_twelve_bits_split_and_join():
    fine_values = np.arange(-2032, 2033)
    high = np.floor((fine_values + 8)/16)
    low = fine_values - 16*high + 8
    assert high.min() == -127 and high.max() == 127 and low.min() == 0 and low.max() == 15
    assert np.array_equal(16*(high + (low - 8)/16), fine_values)
