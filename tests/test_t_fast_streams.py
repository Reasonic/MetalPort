import os
from pathlib import Path

import numpy as np
import pytest

from validation.gguf import build_t_decode_release as release
from validation.gguf import build_t_fast_streams as fast

needs_sources = pytest.mark.skipif("MP_TEST_METAL_SRC" not in os.environ, reason="needs the pinned Metal sources")


@pytest.fixture(scope="module")
def raw():
    src = Path(os.environ["MP_TEST_METAL_SRC"])
    return {name: (src / name).read_text() for name in fast.HASHES}


@needs_sources
def test_only_the_residual_update_changes(raw):
    base = release.patch_sources(raw, "fastTileChain")
    out = fast.patch_sources(raw, "rows16")
    assert {name for name in out if out[name] != base[name]} == {fast.HOST, fast.NORM}
    assert out[fast.NORM].startswith(base[fast.NORM])     # every old kernel stays
    assert "MPTRACE ROWS16" not in out[fast.HOST]
    assert "MPTRACE ROWS16" in fast.patch_sources(raw, "rows16Audit")[fast.HOST]


@needs_sources
def test_every_kernel_the_host_names_exists_and_reads_the_streams(raw):
    out = fast.patch_sources(raw, "rows16")
    names = {f"kernel_mp_rows16_{n}" for n in ("norm_in", "open_in", "eight_in", "eight_both", "eight_out", "open_eight_in", "open_eight_both", "open_eight_out")}
    for name in names:
        assert f'"{name}"' in out[fast.HOST] and out[fast.NORM].count(f"kernel void {name}(") == 1
        body = out[fast.NORM].split(f"kernel void {name}(")[1].split("\n}\n")[0]
        assert ("short4 * residual" in body) == (not name.endswith("_out"))
        assert ("short4 * updated" in body) == name.endswith(("_out", "_both"))
    # DSV4_HC_POST takes the block, the streams and their weights, in this order.
    assert "update->src[1]->view_src ? update->src[1]->view_src : update->src[1]" in out[fast.HOST]


@needs_sources
def test_unknown_mode_is_refused(raw):
    with pytest.raises(ValueError):
        fast.patch_sources(raw, "rows8")


def store(rows):
    top = np.abs(rows).max(-1, keepdims=True)
    unit = np.where(top > 1e-30, top/np.float32(32767), np.float32(1))
    return np.clip(np.rint(rows/unit), -32767, 32767).astype(np.int16), unit


@pytest.mark.parametrize("size", [1e-25, 1e-6, 1, 7e4, 1e30])
def test_rows_never_overflow_and_a_kept_row_gets_no_new_error(size):
    rows = np.random.default_rng(1).normal(size=(16, 2048)).astype(np.float32)*np.float32(size)
    rows[0] = 0
    kept, unit = store(rows)
    back = kept*unit
    assert np.isfinite(back).all() and (np.abs(back - rows) <= unit*0.51).all()
    again, _ = store(back)
    assert np.array_equal(again, kept)


def test_the_scales_fit_behind_the_values():
    for tokens in (1024, 1025, 4096):
        cells, rows = 2048*4*tokens, 4*tokens
        assert (cells*2 + 255)//256*256 + rows*4 <= cells*4


@pytest.mark.parametrize("large", [1, 30, 300])
def test_error_after_80_layers_stays_below_the_rounding_of_the_block_input(large):
    rng = np.random.default_rng(2)
    full = rng.normal(size=(64, 2048)).astype(np.float32)
    full[:, ::511] *= large
    kept, unit = store(full)
    for _ in range(80):
        add = rng.normal(size=full.shape).astype(np.float32)
        full = full + add
        kept, unit = store(kept*unit + add)
    top = np.abs(full).max(-1, keepdims=True)
    twelve = np.rint(full*2032/top)*top/2032
    rms = lambda x: np.sqrt(np.mean((x - full)**2, dtype=np.float64))
    assert rms(kept*unit) < 0.7*rms(twelve)
