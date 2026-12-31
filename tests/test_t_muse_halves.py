"""The sources of Muse prompts in pieces, and the order of their steps. Nothing here uses the GPU or the Neural Engine."""
import os
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pytest

from metalport.gguf import engine
from validation.gguf import build_modes, build_t_m2_prompt as m2, build_t_muse_halves as halves
from validation.gguf.build_prefill import HOST
from validation.gguf.build_prefill_v2 import MATMUL

SOURCE = os.environ.get("MP_TEST_METAL_SRC")
needs_source = pytest.mark.skipif(not SOURCE, reason="needs the pinned Metal sources")


@pytest.fixture(scope="module")
def raw():
    names = {**build_modes.hashes("exactAllRelease"), **build_modes.hashes("fastTileChain"), **halves.HASHES}
    return {name: (Path(SOURCE) / name).read_text() for name in names}


@needs_source
def test_only_the_option_changes_fast_mode(raw):
    plain, pieces = (build_modes.patch_sources(raw, "fastTileChain", pieces=v) for v in (False, True))
    exact = build_modes.patch_sources(raw, "exactAllRelease", pieces=True)
    assert "mp_share" not in "".join(plain.values()) and "mp_share" not in "".join(exact.values())
    host = pieces[HOST]
    # Results are added before a node is encoded, and the product itself no longer waits.
    assert host.count("    mp_share_settle(ctx, idx);\n") == 1 and "if (pair) mp_pair_join(enc)" not in host
    assert "if (mp_in_pieces(gf)) return;" in pieces[halves.ORDER]
    assert pieces[MATMUL].count("kernel void kernel_mp_pieces_add(") == 1
    assert "mp_share_open" in pieces[m2.DEVICE_H]


@needs_source
def test_the_graph_is_changed_once_and_only_for_long_prompts():
    root = Path(SOURCE).parents[2]
    text = halves.graph((root / halves.GRAPH).read_text())
    for part in ('std::getenv("MP_SHARE")', "n_tokens > size", "ubatch.n_seqs_unq == 1", "cparams.flash_attn", "loras->empty()"):
        assert text.count(part) == 1
    assert text.count("for (int il = first_layer; il < n_layer; ++il) {") == 1 and "@" not in halves.graph("".join(
        ('#include "models.h"\n', "    for (int il = 0; il < n_layer; ++il) {\n        // expose")))
    # With many sequences in one cache, attention reads listed cells. Every piece needs that list.
    assert "part(mask.raw, p), mask.rows," in text
    assert "graph_nodes_per_tensor() const override { return 32; }" in halves.header((root / halves.HEADER).read_text())


@pytest.mark.parametrize("count", [2, 3, 4])
def test_steps_come_in_an_order_that_every_piece_can_follow(count, layers=5):
    """The loop of graph(), with what each part needs. A piece reads the cache rows of the pieces before it."""
    late, steps, done, engine_work = 2 if count > 2 else 1, layers*count, set(), []
    for i in range(steps + count):
        il, k = divmod(i, count)
        if il:
            assert ("down", il - 1, k) in done
            done.add(("close", il - 1, k))
        if i < steps:
            assert not il or ("close", il - 1, k) in done
            assert all(("attention", il, before) in done for before in range(k))
            done.add(("attention", il, k))
        j = i - late
        if 0 <= j < steps:
            assert ("open", j//count, j % count) in done
            done.add(("down", j//count, j % count))
            engine_work.append(("down", j))
        if i < steps:
            done.add(("open", il, k))
            engine_work.append(("open", i))
    assert all((part, il, k) in done for part in ("attention", "open", "down", "close") for il in range(layers) for k in range(count))
    if count > 2:           # another piece's products lie between a piece's first two and its last
        assert all(engine_work.index(("down", j)) - engine_work.index(("open", j)) > 1 for j in range(steps - 1))


def test_shares_fit_the_kernels():
    for (columns, rows), part in halves.ROWS.items():
        assert part < rows and part % 64 == 0 and (rows - part) % 32 == 0 and columns % 256 == 0
    assert halves.NAMES == ("6656x19968.mlmodelc", "19968x6656.mlmodelc")


def test_the_engine_uses_it_on_an_m4_max_only():
    for chip, right in (("Apple M4 Max", True), ("Apple M4", False), ("Apple M4 Pro", False), ("Apple M5 Max", False), ("Apple M2", False)):
        with patch.object(engine, "_chip", return_value=chip.split()):
            assert engine._is_m4_max() is right


def test_the_version_of_macos():
    for text, version in (("26.5.1\n", 26), ("15.7\n", 15), ("13.3\n", 13), ("", 0)):
        with patch.object(engine.subprocess, "run", return_value=SimpleNamespace(stdout=text)):
            assert engine._macos() == version


@pytest.mark.parametrize("chip, macos, share, unit", [("Apple M4 Max", 26, True, "1"), ("Apple M4 Max", 15, False, "1"), ("Apple M4 Max", 13, False, "1"), ("Apple M2", 26, False, None)])
def test_older_macos_keeps_the_gpu_kernels(tmp_path, chip, macos, share, unit):
    """Only the Neural Engine part needs macOS 26."""
    (tmp_path / "share").mkdir()
    with patch.object(engine, "_chip", return_value=chip.split()), patch.object(engine, "_macos", return_value=macos):
        env = engine._pieces(tmp_path, {})
        assert engine._pieces(tmp_path / "share", {}) == {}         # a build without --pieces
        assert engine._pieces(tmp_path, {"MP_M2_UNIT": "0"}).get("MP_M2_UNIT", "0") == "0"
    assert ("MP_SHARE" in env, env.get("MP_M2_UNIT")) == (share, unit)
