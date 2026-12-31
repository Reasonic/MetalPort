"""The M5's part of fast mode with --pieces: the sources only, nothing runs on a GPU."""
import os
import re

import pytest

from validation.gguf import build_modes, build_t_muse_halves as halves
from validation.gguf.build_prefill import HOST
from validation.gguf.build_prefill_v2 import MATMUL

SOURCE = os.environ.get("MP_TEST_METAL_SRC")
pytestmark = pytest.mark.skipif(not SOURCE, reason="needs llama.cpp's Metal sources")


@pytest.fixture(scope="module")
def built():
    from pathlib import Path
    raw = {name: (Path(SOURCE) / name).read_text() for name in {**build_modes.hashes("fastTileChain"), **halves.HASHES}}
    return build_modes.patch_sources(raw, "fastTileChain", pieces=True), build_modes.patch_sources(raw, "fastTileChain")


def function(text, start):
    first = text.index(start)
    return text[first:text.index("\n}\n", first) + 3]


def test_every_kernel_that_the_host_asks_for_exists(built):
    src, _ = built
    shaders = "".join(v for k, v in src.items() if k.endswith(".metal"))
    for name in re.findall(r'"(kernel_mp_(?:unit|apart|share|pieces|flat_rows|draft)\w*)"', src[HOST]):
        assert re.search(rf"kernel void {name}\(|host_name\(\"{name}\"\)" if not name.endswith("_") else name, shaders), name


def test_only_the_option_brings_it(built):
    for name in ("mp_unit_norms", "mp_share_glu", "mp_share_early"):
        assert name in built[0][HOST] and name not in built[1][HOST]


def test_kept_scales_and_early_weights_follow_a_check_of_the_layout(built):
    host = built[0][HOST]
    early = function(host, "static void mp_share_early(ggml_metal_op_t ctx, int idx) {")
    assert early.index("!mp_tiles_fit(op)") < early.index("mp_scales_run(") < early.index("mp_compact_place(w)")
    assert "if (tiles && mp_scales_keep(" in host and "if (small && !mp_scales_keep(" in host
    assert host.count("mp_scales_run(ctx, ") == 3
    # A matrix may get the address of one that was freed.
    assert "if (seen != mp_buffers_freed()) { places.clear();" in host


def test_results_in_16_bits_go_to_products_only(built):
    host = built[0][HOST]
    norms = function(host, "static int mp_unit_norms(ggml_metal_op_t ctx, int idx) {")
    assert "reader->op != GGML_OP_MUL_MAT || s != 1 || src != t[4] || !mp_tiles_fit(reader) || !mp_muse_takes(reader)) return 0;" in norms
    assert "GGML_TENSOR_FLAG_OUTPUT" in norms and "!ctx->mp_private(idx + 4, uses)) return 0;" in norms
    # Written over an input only at the same place, and registered, so that the next node waits.
    assert "if (!mp_apart(t[4], t[2])) return 0;" in norms and "t[i]->data != v->data) {  return 0; }" in norms
    assert norms.index("ggml_metal_op_concurrency_check(") < norms.index("dispatch_threadgroups(") < norms.index("ggml_metal_op_concurrency_add(")
    for name in ("sizes", "peaks", "inputs", "inputs_all"):
        assert host.count(f'"kernel_mp_apart_{name}_spread"') == 2            # with other workers, and for the GPU alone


def test_the_builder_wants_the_models_of_both_chips(tmp_path):
    for name in halves.NAMES:
        (tmp_path / "models" / name).mkdir(parents=True)
    with pytest.raises(ValueError, match="both chips"):
        build_modes.build(tmp_path / "source", tmp_path / "release", tmp_path / "out", pieces=tmp_path / "models")
