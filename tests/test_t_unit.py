"""The M5's part of fast mode with --pieces: the sources only, nothing runs on a GPU."""
import os
import re
import subprocess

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
    readers = function(host, "static bool mp_products_only(ggml_metal_op_t ctx, int idx) {")
    assert "reader->op != GGML_OP_MUL_MAT || s != 1 || src != t || !mp_tiles_fit(reader) || !mp_muse_takes(reader)) return false;" in readers
    assert "GGML_TENSOR_FLAG_OUTPUT" in readers and "ctx->mp_private(idx, uses);" in readers
    gate = function(host, "static int mp_unit_gate(ggml_metal_op_t ctx, int idx) {")
    assert "if (!mp_products_only(ctx, idx + 4)) return 0;" in norms and "!mp_products_only(ctx, idx + 1)" in gate
    # Written over an input only at the same place, and registered, so that the next node waits.
    assert "if (!mp_apart(t[4], t[2])) return 0;" in norms and "t[i]->data != v->data) {  return 0; }" in norms
    for code in (norms, gate):
        assert code.index("mp_nodes_wait(") < code.index("dispatch_threadgroups(") < code.index("mp_nodes_done(") < code.index("mp_thin.push_back(")
    for name in ("sizes", "peaks", "inputs", "inputs_all"):
        assert host.count(f'"kernel_mp_apart_{name}_spread"') == 2            # with other workers, and for the GPU alone


def test_the_builder_wants_all_models(tmp_path):
    for name in halves.NAMES[1:]:
        (tmp_path / "models" / name).mkdir(parents=True)
    with pytest.raises(ValueError, match="four Core ML models"):
        build_modes.build(tmp_path / "source", tmp_path / "release", tmp_path / "out", pieces=tmp_path / "models")


def test_older_chips_calculate_products_of_one_input_together(built):
    src, plain = built
    host = src[HOST]
    group = function(host, "static int mp_m2_encode(ggml_metal_op_t ctx, int idx) {")
    assert "op->src[1] != first->src[1]" in group and "ggml_get_src_scale(op, 0)" in group
    # Asked before anything starts, prepared, one barrier, calculated.
    order = [group.index(x) for x in ("MP_M2_ASK", "mp_nodes_wait(", "MP_M2_PREPARE", "memory_barrier(", "MP_M2_PRODUCT")]
    assert order == sorted(order) and group.count("memory_barrier(") == 1
    part = function(host, "static int mp_m2_encode_part(ggml_metal_op_t ctx, int idx, int part, mp_m2_state & state) {")
    asked = part.index("if (part == MP_M2_ASK) return add ? 2 : 1;")
    assert asked < part.index("mp_share_begin(ctx, op)") and part.rindex("return 0;") < asked
    assert part.index("if (part == MP_M2_PREPARE) return 1;") < part.index("ggml_metal_encoder_memory_barrier(enc);")
    assert "mp_m2_state" not in plain[HOST]


def test_only_a_shared_product_gets_16_bits(built):
    host, shader = built[0][HOST], built[0][MATMUL]
    glu = function(host, "static int mp_share_glu(ggml_metal_op_t ctx, int idx) {")
    assert "!(u.tiles && g.tiles) && !(u.small && g.small)" in glu and "mp_m2_shares(ctx, reader)" in glu
    assert "MP_M2_ASK, none) != 1" in function(host, "static bool mp_m2_shares(ggml_metal_op_t ctx, int idx) {")
    after = host.index("mp_m2_encode(ctx, idx) : 0) return done;")
    assert 'GGML_ABORT("a 16-bit input for a kernel of 32 bits")' in host[after:after + 400]
    # One kernel of each kind for both sorts of chips.
    old = shader[shader.index("// SwiGLU of two products straight from the sums of the other workers. The parts"):]
    assert "mpp::" not in old[:old.index("#endif")]
    for name in ("unit_glu", "unit_glu_rest", "apart_sizes_thin", "apart_peaks_thin", "apart_inputs_thin"):
        assert shader.count(f"kernel void kernel_mp_{name}(") == 2 and old.count(f"kernel void kernel_mp_{name}(") == 1


def test_the_last_tokens_get_a_threadgroup_of_their_size(built, tmp_path):
    """Empty places in a threadgroup cost as much as full ones."""
    host, shader = built[0][HOST], built[0][MATMUL]
    code = function(host, "static bool mp_muse_encode(ggml_metal_op_t ctx, const ggml_tensor * op, int idx) {")
    last = re.search(r"const int last = (.+?), full = (.+?);", code)
    rule = "int main() { for (int n = 128; n <= 2048; ++n) { const int dims[3] = {0, 0, n}, last = %s, full = %s; std::printf(\"%%d %%d\\n\", last, full); } }" % last.groups()
    (tmp_path / "a.cpp").write_text("#include <cstdio>\n" + rule)
    subprocess.run(["c++", "-std=c++17", tmp_path / "a.cpp", "-o", tmp_path / "a"], check=True)
    out = subprocess.run([tmp_path / "a"], check=True, capture_output=True, text=True).stdout.split("\n")
    for n, line in enumerate(out[:-1], 128):
        last, full = map(int, line.split())
        rest = last % 256
        assert rest in (0, 64, 128, 192) and 0 <= full*256 + rest - n < 64          # all tokens, and fewer than 64 places empty
    for tokens in (64, 128, 192, 256):
        assert f"MP_WIDE({tokens})" in shader
    assert "span[1]" in code and "rb = span.x + slot%across*TOKENS" in shader
