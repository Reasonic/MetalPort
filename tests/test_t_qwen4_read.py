"""The sources of Qwen4 prompts in pieces, and the order of their steps. Nothing here uses the GPU or the Neural Engine."""
import os
from pathlib import Path

import pytest

from validation.gguf import build_modes, build_replay_prune, build_t_m2_prompt as m2, build_t_muse_halves as halves, build_t_qwen4_draft as draft, build_t_qwen4_pieces as pieces, build_t_tree as tree
from validation.gguf.build_prefill import HOST
from validation.gguf.build_prefill_v2 import MATMUL

SOURCE = os.environ.get("MP_TEST_METAL_SRC")
needs_source = pytest.mark.skipif(not SOURCE, reason="needs the pinned Metal sources")


@pytest.fixture(scope="module")
def built():
    names = {**build_modes.hashes("exactAllRelease"), **build_modes.hashes("fastTileChain"), **halves.HASHES}
    raw = {name: (Path(SOURCE) / name).read_text() for name in names}
    return [build_modes.patch_sources(raw, mode, pieces=on) for mode, on in (("fastTileChain", True), ("fastTileChain", False), ("exactAllRelease", True))]


@needs_source
def test_only_fast_mode_with_pieces_changes(built):
    fast, *others = built
    assert all("mp_read_" not in "".join(src.values()) for src in others)
    host = fast[HOST]
    # Results are added before anything else looks at the node, and a product goes to the Neural Engine before the GPU's kernels are asked.
    assert host.count("    mp_read_settle(ctx, idx);\n") == 1 and host.index("    mp_share_settle(ctx, idx);\n") < host.index("    mp_read_settle(ctx, idx);\n")
    assert host.count("if (mp_read_begin(ctx, idx)) return 1;\n        if (mp_slim_encode(ctx, op)) return 1;") == 1
    assert "@available(macOS 26, *)" in fast[m2.DEVICE][fast[m2.DEVICE].index("static bool mp_read_load("):]
    assert "@SHAPES@" not in "".join(fast.values()) and "@LEAST@" not in "".join(fast.values())


@needs_source
def test_exact_kernels_have_a_switch_and_only_without_a_matrix_unit(built):
    host = built[0][HOST]
    for name in ("HEADS", "DELTA", "INDEX"):
        assert host.count(f'mp_read_part(ctx, "{name}")') == 1
    assert "return !ggml_metal_device_get_props(ctx->dev)->has_tensor && " in host


@needs_source
def test_new_kernels_are_for_chips_without_a_matrix_unit(built):
    guards, seen = [], []
    for line in built[0][MATMUL].splitlines():
        if line.startswith("#if"): guards.append(line.strip())
        elif line.startswith("#endif"): guards.pop()
        elif "kernel void kernel_mp_read_" in line: seen.append(guards[-1])
    assert seen == ["#ifndef GGML_METAL_HAS_TENSOR"]*2


@needs_source
def test_the_graph_composes_with_the_other_changes():
    root = Path(SOURCE).parents[2]
    before = {**halves.sources(), **tree.sources(), **draft.sources()}
    after = pieces.sources(before)
    assert set(after) == {*before, pieces.GRAPH, pieces.HEADER} and pieces.GRAPH in draft.sources()
    head = after[pieces.HEADER]((root / pieces.HEADER).read_text())
    assert head.count("int mp_pieces(") == 1
    first = head.index("struct llama_model_qwen4exp ")
    assert "graph_nodes_per_tensor() const override { return 64; }" in head[first:head.index("\n};\n", first)]


def test_the_scheduler_gets_one_view_of_each_input_for_a_piece():
    steps = pieces.CODE[pieces.CODE.index("    const auto open = [&]"):]
    assert "part(" not in steps
    for name in ("keys", "values", "cells", "pool", "tail"):
        assert pieces.CODE.count(f"p.{name} = part(") == 1


@pytest.mark.parametrize("count", [2, 3, 4])
def test_steps_come_in_an_order_that_every_piece_can_follow(count, layers=5):
    """The loop of mp_pieces(), with what each step needs."""
    late, steps, done = min(count, 3), layers*count, set()
    for t in range(steps + late):
        for name, i in (("close", t - late), ("open", t), ("middle", t - 1)):
            if not 0 <= i < steps: continue
            il, k = divmod(i, count)
            if name == "open": assert not il or ("close", il - 1, k) in done
            if name == "middle": assert ("open", il, k) in done and (not k or ("middle", il, k - 1) in done)      # it goes on with the state of the piece before
            if name == "close": assert ("middle", il, k) in done
            done.add((name, il, k))
    assert len(done) == 3*steps


def sizes(n, large=pieces.SIZES[0], small=pieces.SIZES[1]):
    """mp_piece_sizes() without its switch for trials."""
    rest = n % large
    if n < 2*pieces.LEAST or n > pieces.MOST*large: return []
    out = []
    if n <= 2*small or (rest and rest <= 2*small - large):
        while n > 2*small: out.append(large); n -= large
        half = (n//2 + 63)//64*64
        return [*out, half, n - half]
    while n > 0: out.append(min(n, large)); n -= large
    return out


def test_piece_sizes_cover_the_prompt_and_fit_the_models():
    for n in range(1, 4097):
        s = sizes(n)
        assert not s or (sum(s) == n and 2 <= len(s) <= pieces.MOST + 1 and max(s) <= pieces.SIZES[0] and min(s) > 0)
    assert sizes(4096) == [1024]*4 and sizes(1078) == [576, 502] and sizes(511) == []
