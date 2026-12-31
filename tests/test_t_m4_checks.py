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
    assert fast[checks.FEW].count("kernel_mp_rows_q4_K_one_nt") == 6 and "kernel_mp_rows_q4_K" not in exact[checks.FEW]
    # Off without MP_M2_UNIT=1, with a matrix unit, and for blocks with several scales.
    rule = checks.CODE
    assert all(part in rule for part in ("!ggml_metal_device_get_props(dev)->has_tensor", '!std::strcmp(unit, "1")', '"CHECKS"', "mp_muse_uniform("))


def test_codes_minus_eight_give_the_same_product():
    """d*q - m = d*(q - 8) + (8*d - m), and steps and lanes of the kernel cover every column once."""
    r = np.random.default_rng(1)
    q, x, d, m = r.integers(0, 16, 64), r.standard_normal(64), 0.013, 0.09
    total, seen = 0, []
    for h in range(2):
        for s in range(4):
            for j in range(8):          # column j of the weight tile is row j of the input tile
                weight = 32*h + 8*(j//2) + 4*(j % 2) + s        # lane fn = j & ~1 reads bytes 8*(fn/2), the second word for odd j
                value = 4*j + 32*h + s                          # lane fm = j reads float4 number j, 8 further for the high halves
                assert weight == value
                seen.append(weight)
                total += (q[weight] - 8)*x[value]
    assert sorted(seen) == list(range(64))
    assert np.isclose(d*total + (8*d - m)*x.sum(), ((d*q - m)*x).sum())
