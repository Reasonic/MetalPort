"""16-bit inputs for checks on Macs without a matrix unit, and the draft's small copy of the output matrix. Sources only, nothing runs on a GPU."""
import os
from pathlib import Path
import re

import pytest

from validation.gguf import build_modes, build_t_draft_copy as copied, build_t_m4_half as half, build_t_muse_halves as halves, build_t_unit_rows as unit
from validation.gguf.build_prefill import HOST
from validation.gguf.build_prefill_v2 import MATMUL
from validation.gguf.build_t_muse_rows import KERNELS as FEW

SOURCE = os.environ.get("MP_TEST_METAL_SRC")
needs_source = pytest.mark.skipif(not SOURCE, reason="needs llama.cpp's Metal sources")


@pytest.fixture(scope="module")
def built():
    raw = {name: (Path(SOURCE) / name).read_text() for name in {**build_modes.hashes("fastTileChain"), **halves.HASHES}}
    return {mode: build_modes.patch_sources(raw, mode, pieces=mode != "exact") for mode in (build_modes.EXACT, "fastTileChain")}


def function(text, start):
    first = text.index(start)
    return text[first:text.index("\n}\n", first) + 3]


def test_the_shaders_work_before_macos_26():
    # Metal has no lambda expressions before 4.0, and one error there would stop the whole library.
    for text in (half.preparing() + half.KERNELS, copied.KERNELS):
        assert not re.search(r"\[[&=]?\]\s*\(", text) and "matmul2d" not in text and "cooperative_tensor" not in text


def test_both_passes_over_the_inputs_write_the_sums():
    text = half.preparing()
    assert text.count("device float * sums [[buffer(8)]]") == text.count("sums[n*(a.K/256) + id] = s;") == 2
    assert half.SPANS*256 == 32768 and "threadgroup float share[8*128];" in text
    # Only the names differ from the M5's kernels, so both compile side by side.
    assert "mp_unit_" not in text and "kernel_mp_unit_gather" in unit.KERNELS


@needs_source
def test_only_fast_mode_has_them(built):
    exact, fast = built.values()
    for name in ("mp_half_encode", "mp_small_run"):
        assert name in fast[HOST] and name not in exact[HOST]
    assert "kernel_mp_half_rows" in fast[FEW] and "kernel_mp_half" not in exact.get(FEW, "")


@needs_source
def test_the_host_asks_for_kernels_that_exist(built):
    fast = built["fastTileChain"]
    shaders = "".join(v for k, v in fast.items() if k.endswith(".metal"))
    names = set(re.findall(r'"(kernel_mp_(?:half|small)_\w*|kernel_mp_unit_rows_small)"', fast[HOST]))
    assert {"kernel_mp_half_rows_1", "kernel_mp_half_rows_2", "kernel_mp_half_inputs", "kernel_mp_small_pick", "kernel_mp_unit_rows_small"} <= names
    for name in names - {"kernel_mp_half_gather_"}:
        assert re.search(rf'kernel void {name}\(|host_name\("{name}"\)', shaders), name


@needs_source
def test_a_product_is_taken_only_with_the_compact_order_and_the_switch(built):
    host = built["fastTileChain"][HOST]
    takes = function(host, "static bool mp_half_takes(")
    for need in ("!mp_half_level(ctx)", "ne[1] > 16", "!mp_compact_checks(ctx->lib, op)", "ggml_get_src_scale(op, 0)"):
        assert need in takes
    level = function(host, "static int mp_half_level(")
    assert "->has_tensor" in level and 'std::getenv("MP_HALF_ROWS")' in level and 'std::strcmp(unit, "1")' in level
    # The kernel that does the additions after a product is asked only once the product is taken.
    run = function(host, "static int mp_half_encode(")
    assert run.index("if (!mp_half_takes(ctx, op)) return 0;") < run.index("ggml_metal_op_try_fusion(")
    assert run.index("kernel_mp_half_inputs") < run.index("ggml_metal_op_concurrency_reset(ctx);\n        ctx->mp_unit_own") < run.index("mp_late_pipeline(ctx, rt == 2")


@needs_source
def test_the_small_copy_is_for_a_search_of_the_best_words_only(built):
    host, shader = built["fastTileChain"][HOST], built["fastTileChain"][MATMUL]
    wanted = function(host, "static int mp_small_wanted(")
    assert "GGML_OP_TOP_K" in wanted and "return t ? words : 0;" in wanted and "MP_DRAFT_COPY" in wanted
    run = function(host, "static bool mp_unit_encode(")
    assert run.index("mp_small_wanted(ctx, op, idx)") < run.index("kernel_mp_unit_rows_small") < run.index("mp_small_run(")
    assert "seen == mp_buffers_freed()" in function(host, "static bool mp_small_copy(")       # another model may get the same address
    assert shader.count("LAYOUT == 3") == 5


def test_two_upper_bits_reach_their_places():
    """The packing of the copy and the unpacking of the product, for all pairs of codes, as in the shader."""
    for seed in range(4096):
        four = (seed*2654435761) & 0xffffffff
        a = four >> 2 & 0x33333333
        b = a | a >> 6
        two = (b & 0xff) | (b >> 8 & 0xff00)
        spread = (two & 0xff) | (two & 0xff00) << 8
        for h in range(2):
            twos = spread << (4 if h else 8)
            for column, bits in ((0, twos & 0x03000300), (1, twos >> 2 & 0x03000300)):
                for k in range(2):
                    code = four >> 8*(column + 2*k) + 4*h & 15
                    assert (bits >> 16*k & 0x3ff) == (code & 12) << 6
