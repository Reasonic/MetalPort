"""The sources of the cheaper draft checks. Nothing here uses the GPU."""
import os
from pathlib import Path

import numpy as np
import pytest

from validation.gguf import build_modes, build_t_m4_checks as checks

SOURCE = os.environ.get("MP_TEST_METAL_SRC")


@pytest.mark.skipif(not SOURCE, reason="needs the pinned Metal sources")
def test_only_fast_mode_gets_the_kernels():
    raw = {name: (Path(SOURCE) / name).read_text() for mode in ("exactAllRelease", "fastTileChain") for name in build_modes.hashes(mode)}
    fast, exact = build_modes.patch_sources(raw, "fastTileChain"), build_modes.patch_sources(raw, "exactAllRelease")
    assert "mp_checks_on(lib, op)" in fast[checks.DEVICE] and "mp_checks_on" not in exact[checks.DEVICE]
    assert fast[checks.FEW].count("kernel_mp_rows_q4_K_bits_nt") == 6 and "kernel_mp_rows_q4_K" not in exact[checks.FEW]
    # Off without MP_M2_UNIT=1, with a matrix unit, and for blocks with several scales.
    rule = checks.CODE
    assert all(part in rule for part in ("!ggml_metal_device_get_props(dev)->has_tensor", '!std::strcmp(unit, "1")', '"CHECKS"', "mp_muse_uniform("))


def test_two_codes_at_once_give_the_same_product():
    """The kernel's shifts give 8 + code/2 for the right columns, every column once, and d*q - m = 2*d*(8 + q/2) - 16*d - m."""
    for part in ("two >> 2 : two << 6", "two >> 6 : two << 2", "& 0x03c003c0u) | 0x48004800u", "s < 2 ? q.xz : q.yw", "-16*scale.x - scale.y", "fma(2*scale.x"):
        assert part in checks.KERNELS
    r = np.random.default_rng(1)
    q, x, d, m = r.integers(0, 16, 64), r.standard_normal(64), 0.013, 0.09
    raw = np.array([q[i] | q[i + 32] << 4 for i in range(32)], np.uint8)       # one byte has columns i and i + 32
    total, seen = 0, []
    for fn in range(0, 8, 2):                                               # lane fn reads bytes 4*fn .. +7 and holds input rows fn and fn + 1
        words = raw[4*fn:4*fn + 8].view(np.uint16)
        for s in range(4):
            low, high = ((0, 2), (1, 3))[s >= 2]
            two = int(words[low]) | int(words[high]) << 16
            for h, moved in ((0, two >> 2 if s % 2 else two << 6), (1, two >> 6 if s % 2 else two << 2)):
                values = np.array([(moved & 0x03c003c0) | 0x48004800], np.uint32).view(np.float16)
                for e in range(2):
                    column = 4*(fn + e) + 32*h + s
                    assert values[e] == 8 + q[column]/2
                    seen.append(column)
                    total += float(values[e])*x[column]
    assert sorted(seen) == list(range(64))
    assert np.isclose(2*d*total + (-16*d - m)*x.sum(), ((d*q - m)*x).sum())
