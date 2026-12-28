import os
from pathlib import Path

import pytest

from validation.gguf import build_t_muse as muse
from validation.gguf import build_t_muse_rows as rows

SRC = os.environ.get("MP_TEST_METAL_SRC")


def choose(threads, nsg, nt, rt=2):
    """The rule of mp_rows_tiles. threads: what the pipeline with 32 weight rows allows. Returns the weight tiles of 8 rows."""
    return 2 if rt == 2 and nt == 4 and nsg * 32 <= threads < 512 else nt


def test_the_rule_on_the_thread_limits_of_an_m2():
    assert choose(384, 8, 4) == 2           # IQ2_XXS, Q5_K, Q6_K and Q8_0
    assert choose(512, 8, 4) == 4           # Q4_K keeps stock's choice
    assert choose(384, 16, 4) == 4          # stock lowers nsg here, which changes the sums. Leave it alone
    assert choose(384, 8, 2) == 2 and choose(384, 8, 1) == 1
    assert choose(384, 8, 4, rt=1) == 4     # up to 8 rows


@pytest.mark.skipif(not SRC, reason="set MP_TEST_METAL_SRC to ggml/src/ggml-metal of the pinned source")
@pytest.mark.parametrize("mode", rows.MODES)
def test_only_the_tile_choice_and_one_kernel_are_added(mode):
    raw = {k: (Path(SRC) / k).read_text() for k in rows.HASHES}
    base = raw if mode == "stockRows" else {**raw, **muse.patch_sources(raw, "museExact")}
    out = rows.patch_sources(raw, mode)
    assert {k for k in out if out[k] != base[k]} == {rows.DEVICE, rows.KERNELS}
    kept = iter(out[rows.DEVICE].splitlines())
    assert all(line in kept for line in base[rows.DEVICE].splitlines())
    assert out[rows.KERNELS].startswith(base[rows.KERNELS])
    assert "tiling.nsg =" not in rows.CODE          # the split of the columns stays
    # The added kernel is stock's, except for its name and the order of one sum.
    added = rows.kernel(base[rows.KERNELS]).removeprefix(rows.ORDERED).removesuffix(rows.INSTANCE)
    start = base[rows.KERNELS].index(rows.HEAD)
    stock = base[rows.KERNELS][start:start + len(added) + 200].splitlines()
    other = [(a, b) for a, b in zip(added.splitlines(), stock) if a != b]
    assert len(other) == 2 and "kernel void" in other[0][0] and "mp_rows_sum(" in other[1][0]
    assert '"kernel_mp_rows_q5_K_f32_nt2_rt2"' in out[rows.DEVICE] and "GGML_TYPE_Q4_K" not in rows.CODE
    assert '"15.", 3' in rows.CODE and "known && !props->has_tensor" in rows.CODE       # only where equal bits were shown
