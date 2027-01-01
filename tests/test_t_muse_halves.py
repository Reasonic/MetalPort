"""The sources of Muse prompts in pieces, and the order of their steps. Nothing here uses the GPU or the Neural Engine."""
import os
import shutil
import subprocess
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
    # Once for chips without a matrix unit, and the same text once for those with one.
    guards, seen = [], []
    for line in pieces[MATMUL].splitlines():
        if line.startswith("#if"): guards.append(line.strip())
        elif line.startswith("#endif"): guards.pop()
        elif line.startswith("kernel void kernel_mp_pieces_add("): seen.append(guards[-1])
    assert sorted(seen) == ["#ifdef GGML_METAL_HAS_TENSOR", "#ifndef GGML_METAL_HAS_TENSOR"]
    assert "mp_share_open" in pieces[m2.DEVICE_H]
    # Products of fewer than 384 tokens have no room behind their last one. Adding the shared rows once wrote there.
    add = pieces[MATMUL][pieces[MATMUL].index("kernel void kernel_mp_pieces_add("):]
    assert "if (int(rb + t) >= a.N) break;" in add[:add.index("#endif")]
    assert host.count("const int mp_rows = mp_share_short(ctx, op);") == 1 and "((mp_rows + nr0 - 1) / nr0)" in host


@needs_source
def test_the_graph_is_changed_once_and_only_for_long_prompts():
    root = Path(SOURCE).parents[2]
    text = halves.graph((root / halves.GRAPH).read_text())
    for part in ('std::getenv("MP_SHARE")', "count > 1 && ubatch", "count = mp_piece_sizes(int(n_tokens), sizes)", "ubatch.n_seqs_unq == 1", "cparams.flash_attn", "loras->empty()"):
        assert text.count(part) == 1
    assert text.count("for (int il = first_layer; il < n_layer; ++il) {") == 1 and "@" not in halves.graph("".join(
        ('#include "models.h"\n', "    for (int il = 0; il < n_layer; ++il) {\n        // expose")))
    # With many sequences in one cache, attention reads listed cells. Every piece needs that list.
    assert "p.mask[swa], mask.rows," in text
    # The scheduler copies every view of an input to the GPU. Views made in each layer took 3 GB for two pieces and 7 for four.
    layer = text[text.index("const auto attention = [&]"):text.index("first_layer = n_layer - 1;")]
    assert "part(" not in layer
    assert text.count("p.mask[swa] = part(") == 1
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
        j = i - late
        def middle():
            if 0 <= j < steps:
                assert ("open", j//count, j % count) in done
                done.add(("down", j//count, j % count))
                engine_work.append(("down", j))
        if late > 1:                # before the attention, so that the Neural Engine and the processor never wait for it
            middle()
        if i < steps:
            assert not il or ("close", il - 1, k) in done
            assert all(("attention", il, before) in done for before in range(k))
            done.add(("attention", il, k))
        if late < 2:
            middle()
        if i < steps:
            done.add(("open", il, k))
            engine_work.append(("open", i))
    assert all((part, il, k) in done for part in ("attention", "open", "down", "close") for il in range(layers) for k in range(count))
    if count > 2:           # another piece's products lie between a piece's first two and its last
        assert all(engine_work.index(("down", j)) - engine_work.index(("open", j)) > 1 for j in range(steps - 1))


def test_shares_fit_the_kernels():
    for ((columns, rows), part), cores in zip(halves.ROWS.items(), halves.CORES):
        assert part + cores <= rows and columns % 256 == 0          # the GPU may have none left
        assert part % 256 == 0 and cores % 64 == 0          # the Neural Engine works in blocks of 256 rows
    assert halves.NAMES == ("6656x19968.mlmodelc", "19968x6656.mlmodelc", "6656x19968-small.mlmodelc", "19968x6656-small.mlmodelc")


@pytest.mark.skipif(not shutil.which("clang++"), reason="needs a C++ compiler")
def test_pieces_of_every_prompt(tmp_path):
    code = halves.cores.fill(halves.SIZES, TOKENS=halves.TOKENS, SMALL=halves.SMALL, MOST=halves.PIECES_MOST)
    (tmp_path / "main.cpp").write_text("#include <algorithm>\n#include <cstdio>\n" + code + """
int main() { for (int n = 1; n <= 5000; ++n) { int s[%d] = {}; const int c = mp_piece_sizes(n, s); std::printf("%%d", c); for (int i = 0; i < c; ++i) std::printf(" %%d", s[i]); std::puts(""); } }
""" % halves.PIECES_MOST)
    subprocess.run(["clang++", "-std=c++17", "-fsanitize=address", tmp_path / "main.cpp", "-o", tmp_path / "main"], check=True)
    lines = subprocess.run([tmp_path / "main"], check=True, capture_output=True, text=True).stdout.splitlines()
    sizes = {n: list(map(int, line.split()))[1:] for n, line in enumerate(lines, 1)}
    for n, pieces in sizes.items():
        assert bool(pieces) == (halves.SMALL < n <= halves.PIECES_MOST*halves.TOKENS)
        if pieces:
            assert sum(pieces) == n and 2 <= len(pieces) <= halves.PIECES_MOST and all(0 < p <= halves.TOKENS for p in pieces)
            assert all(p >= halves.LEAST for p in pieces) or pieces[-1] < halves.LEAST     # only the last one may be left to the GPU
    assert sizes[1129] == [576, 553] and sizes[2048] == [1024, 1024] and sizes[3400] == [1024, 1024, 1024, 328]
    assert sizes[2248] == [1024, 640, 584] and sizes[2100] == [1024, 1024, 52]


def test_the_engine_uses_it_on_two_chips_only():
    for chip, max4, five in (("Apple M4 Max", True, False), ("Apple M5", False, True), ("Apple M4", False, False), ("Apple M4 Pro", False, False), ("Apple M5 Max", False, False), ("Apple M5 Pro", False, False), ("Apple M2", False, False)):
        with patch.object(engine, "_chip", return_value=chip.split()):
            assert (engine._is_m4_max(), engine._is_m5()) == (max4, five)


def test_the_m5_has_settings_of_its_own(tmp_path):
    share = tmp_path / "share"
    with patch.object(engine, "_chip", return_value=["Apple", "M5"]), patch.object(engine, "_macos", return_value=26) as macos:
        assert engine._pieces(tmp_path, {}) == {}          # a build from before
        share.mkdir()
        settings = {"MP_ENGINE_BATCH": "2048", "MP_SHARE_CORES": "0,0", "MP_FIRST_LEAST": "350"}
        assert engine._pieces(tmp_path, {}) == {"MP_SHARE": str(share), "MP_FIRST": "0", **settings}         # the M4 Max's models for short prompts are not for it
        (share / "m5").mkdir()
        assert engine._pieces(tmp_path, {}) == {"MP_SHARE": str(share / "m5"), **settings}
        assert engine._pieces(tmp_path, {"MP_ENGINE_BATCH": "1024"})["MP_ENGINE_BATCH"] == "1024"
        macos.return_value = 15
        assert engine._pieces(tmp_path, {}) == {}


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
