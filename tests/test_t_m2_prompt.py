"""Prompt and draft-check parts for M1 to M4: which mode gets which part, when they stay off, and the memory they ask for."""
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from validation.gguf import build_modes as modes, build_t_m2_prompt as build, build_t_muse as muse, build_t_muse_prompt as pairs, build_t_muse_rows as rows

SOURCE = os.environ.get("MP_TEST_METAL_SRC")
needs_sources = pytest.mark.skipif(not SOURCE, reason="needs the pinned Metal sources")
ALL = (modes.EXACT, *modes.FAST)


@pytest.fixture(scope="module")
def raw():
    return {f: (Path(SOURCE) / f).read_text() for mode in ALL for f in modes.hashes(mode)}


@pytest.fixture(scope="module")
def built(raw):
    return {mode: modes.patch_sources({f: raw[f] for f in modes.hashes(mode)}, mode) for mode in ALL}


@needs_sources
@pytest.mark.parametrize("mode", ALL)
def test_every_mode_gets_the_prompt_parts_and_the_repair(built, mode):
    src = built[mode]
    assert 'mp_m2_part(ctx->dev, "PROMPT") ? mp_m2_encode(ctx, idx) : 0' in src[build.HOST]
    assert src[muse.FUSION].count(muse.REPAIR) == 1
    # The host asks for kernels by name, so each name has to exist.
    for name in ("kernel_mp_m2_inputs", "kernel_mp_m2_weights_", "kernel_mp_m2_product_", "kernel_mp_m2_sum_"):
        assert f'"{name}' in src[build.HOST] and name.rstrip("_") in src[build.MATMUL]
    for kind in build.TYPES:
        assert f"kernel_mp_m2_weights_{kind}" in src[build.MATMUL]


@needs_sources
@pytest.mark.parametrize("mode", ALL)
def test_every_mode_gets_the_tiles_for_9_to_16_rows(built, raw, mode):
    """The host picks the own Q5_K kernel by name, and the rule is off where its bits were not compared."""
    device, kernels = built[mode][rows.DEVICE], built[mode][rows.KERNELS]
    assert "mp_rows_tiles(lib, op, add, tiling);" in device and '"kernel_mp_rows_q5_K_f32_nt2_rt2"' in device
    assert 'host_name("kernel_mp_rows_q5_K_f32_nt2_rt2")' in kernels and kernels.startswith(raw[rows.KERNELS])
    rule = device.split("static bool mp_rows_on(")[1].split("\n}")[0]
    assert "gpu_family == 8" in rule and "has_tensor" in rule and "MP_ROWS16" in rule
    assert modes.hashes(mode)[rows.KERNELS] == rows.HASHES[rows.KERNELS]


@needs_sources
@pytest.mark.parametrize("mode", ALL)
def test_every_mode_gets_the_pairs_for_long_prompts(built, mode):
    """One function decides for the shader and for the threadgroup memory. Two answers would let the kernel write past its memory."""
    src = built[mode]
    assert "mp_pair_walk_on()" in src["ggml-metal-device.m"] and "mp_pair_walk_on()" in src[build.HOST]
    assert "MP_PAIR_WALK" in src[pairs.MATMUL]
    assert "MP_PAIR_WALK" not in src[build.MATMUL] or build.MATMUL == pairs.MATMUL


@needs_sources
@pytest.mark.parametrize("mode", ALL)
def test_each_mode_has_its_own_draft_checks(built, mode):
    host = built[mode][build.HOST]
    assert ('mp_m2_part(ctx->dev, "FEW")' in host) == (mode != modes.EXACT)
    assert ('type == GGML_TYPE_Q4_K && mp_m2_part(ctx->dev, "Q4ROWS")' in host) == (mode == modes.EXACT)


@needs_sources
def test_exact_draft_checks_use_one_row_kernels_for_every_tested_type(built):
    """One type left to the matrix kernels is enough to change the score bits of a drafted request."""
    route = built[modes.EXACT][build.HOST].split("constexpr int mp_direct_mask")[1].split("return ggml_metal_op_mul_mat_mv(ctx, idx);")[0]
    assert route.split(";")[0].strip() == "= 31"
    for kind in ("Q4_K", "Q5_K", "Q6_K", "Q8_0", "BF16", "F32"):
        assert f"GGML_TYPE_{kind}" in route


@needs_sources
@pytest.mark.parametrize("mode", ALL)
def test_no_mode_gives_work_to_the_cpu(built, mode):
    text = "".join(built[mode].values()).replace("mp_pair_walk", "")      # that one is a GPU kernel's order of tiles
    assert "mp_pair" not in text and "Accelerate" not in text and "cblas_" not in text


@needs_sources
def test_the_cpu_gets_rows_only_in_fast_builds_that_ask_for_it(built, raw):
    """Its switch works, one-token graphs never use it, and other chips keep their memory layout."""
    given = lambda mode: {f: raw[f] for f in modes.hashes(mode)}
    assert modes.patch_sources(given(modes.EXACT), modes.EXACT, pair=True) == built[modes.EXACT]
    for mode in modes.FAST:
        src = modes.patch_sources(given(mode), mode, pair=True)
        context, buffer = src[build.CONTEXT], src[build.BUFFER]
        assert 'if (!single && mp_m2_part(ctx->dev, "PAIR")) mp_pair_allow((void *) ctx->cmd_bufs_ext);' in context
        assert context.index("mp_pair_allow((void *)") < context.index("ggml_metal_op_init(ctx->dev, cmd_buf") < context.index("mp_pair_last(")
        assert context.index("mp_pair_last(") < context.index("ctx->mp_tag = cmd_buf;", context.index("mp_pair_last(")) < context.index("mp_pair_allow(NULL);")
        shared = buffer.split("static size_t ggml_backend_metal_buffer_type_shared_get_alignment(")[1].split("\n}")[0]
        assert "mp_m2_chip(" in shared and "? 128 : 32;" in shared
        assert "cblas_sgemm(" in src[build.HOST] and "mp_pair_ready()" in src[build.HOST]


@needs_sources
@pytest.mark.parametrize("mode", ALL)
def test_parts_stay_off_with_a_matrix_unit_even_with_the_switch(built, mode):
    # MP_M2_UNIT=1 turns mp_m2_part on. These two parts must not follow it: other kernels own that scratch and those rows there.
    host = built[mode][build.HOST]
    encode = host.split("static int mp_m2_encode(")[1].split("\n}")[0]
    assert "mp_m2_chip(props) ? mp_m2_scratch(op) : 0" in encode
    assert re.search(r"if \(mp_m2_chip\(ggml_metal_device_get_props\(.*\)\)\) res \+= mp_m2_scratch\(tensor\);", built[mode][build.BUFFER])
    assert all("return !props->has_tensor && " in text.split("static bool mp_m2_chip(")[1].split("\n}")[0] for text in (host, built[mode][build.BUFFER]))
    if mode != modes.EXACT:
        assert f'op->src[1]->ne[1] >= {build.FEW} && !props_dev->has_tensor && mp_m2_part(ctx->dev, "FEW")' in host


@needs_sources
@pytest.mark.parametrize("mode", ALL)
def test_parts_are_on_by_themselves_only_on_the_tested_chip_family(built, mode):
    """Measured on an M2 (Apple family 8) only. MP_M2_UNIT=1 turns the parts on elsewhere, and then the scratch must be there too."""
    parts = [text.split("static bool mp_m2_part(")[1].split("\n}")[0] for text in built[mode].values() if "static bool mp_m2_part(" in text]
    assert len(parts) == 3 and all("gpu_family != 8" in part for part in parts)
    allocator = built[mode][build.BUFFER].split("res += mp_m2_scratch(tensor);")[0].rsplit("if (", 1)[1]
    assert "mp_m2_chip(" in allocator
    chip = built[mode][build.BUFFER].split("static bool mp_m2_chip(")[1].split("\n}")[0]
    assert "gpu_family == 8" in chip and "MP_M2_UNIT" in chip and "has_tensor" in chip


@needs_sources
@pytest.mark.parametrize("mode", ALL)
def test_encoder_and_allocator_share_one_rule(built, mode):
    rule = lambda text: text.split("static size_t mp_m2_scratch(")[1].split("\n}")[0]
    assert rule(built[mode][build.HOST]) == rule(built[mode][build.BUFFER])
    assert f"N < {build.LEAST} " in rule(built[mode][build.HOST])


@pytest.mark.skipif(not shutil.which("clang++"), reason="needs a C++ compiler")
@pytest.mark.parametrize("K,M,N", [(256, 256, 384), (1024, 6144, 385), (4096, 12288, 2044), (12288, 4096, 4096), (2048, 1024, 447)])
def test_scratch_holds_what_the_kernels_write(tmp_path, K, M, N):
    """Offsets as the encoder computes them: padded output, half weights, half inputs in stripes of 64 tokens."""
    body = build.FITS.split("return 32 + ")[1].split(";")[0].replace("@SLICE@", "0")
    (tmp_path / "a.cpp").write_text('#include <cstdint>\n#include <cstdio>\nint main() { const int64_t K = %d, M = %d, N = %d; std::printf("%%lld", (long long) (32 + %s)); }' % (K, M, N, body))
    subprocess.run(["clang++", "-std=c++17", tmp_path / "a.cpp", "-o", tmp_path / "a"], check=True)
    room = 4 * M * N + int(subprocess.run([tmp_path / "a"], check=True, capture_output=True, text=True).stdout)
    stripes = -(-N // 64) * 64
    pad = 15                                # the start is rounded up to 16 bytes
    assert room >= 4 * M * stripes + pad + 2 * K * M + 2 * K * stripes


@needs_sources
def test_few_rows_changes_one_condition(raw):
    base = modes.exact_build.patch_sources({f: raw[f] for f in modes.exact_build.HASHES}, "exactAllRelease")
    out = build.few_rows(base, 5)
    assert {f for f in base if base[f] != out[f]} == {build.HOST}
    added = out[build.HOST].replace(build.one_token.PART, "")
    line = [x for x in added.splitlines() if x not in base[build.HOST].splitlines()]
    assert len(line) == 1 and "ne[1] >= 5" in line[0]


def family_rules(src):
    """Every line that decides whether a chip gets the parts."""
    return [line.strip() for text in src.values() for line in text.splitlines() if "gpu_family != 8)" in line or "gpu_family != 8 ||" in line and "mp_m2_macos" in line or "gpu_family == 8" in line and "mp_rows" not in line and "unit" in line]


@needs_sources
@pytest.mark.parametrize("mode", ALL)
def test_only_exact_mode_is_limited_to_the_checked_macos(built, mode):
    rules = [r for r in family_rules(built[mode]) if "return nullptr" not in r]
    assert len(rules) == 5                      # three times mp_m2_part, two times mp_m2_chip
    assert [("mp_m2_macos()" in r) for r in rules] == [mode == modes.EXACT] * 5
    assert ("mp_m2_notice" in built[mode][build.BUFFER]) == (mode == modes.EXACT)


@pytest.mark.skipif(not shutil.which("clang++"), reason="needs a C++ compiler")
@pytest.mark.parametrize("version,unit,family,expected", [
    ("15.7.9", None, 8, 1), ("26.1", None, 8, 0), ("26.1", "1", 8, 1), ("150.1", None, 8, 0), ("14.6", None, 8, 0),
    ("15.7.9", None, 9, 0), ("15.7.9", "1", 9, 1), ("", None, 8, 0)])
def test_the_limit_as_compiled(tmp_path, version, unit, family, expected):
    """The real functions of exact mode with a made-up macOS version and chip: part, scratch and notice agree."""
    fits = "static bool mp_m2_chip(" + build.FITS.split("static bool mp_m2_chip(")[1].split("\n}\n")[0] + "\n}\n"
    base = {build.BUFFER: build.one_token.PART + fits + "GGML_BACKEND_DL_IMPL(ggml_backend_metal_reg)\n",
            build.HOST: build.one_token.PART + "int ggml_metal_op_encode(ggml_metal_op_t ctx, int idx) {\n return 0; }\n"}
    out = build.one_token.checked_macos(base)
    assert build.one_token.ASKED in out[build.HOST]
    text = (out[build.BUFFER] + build.one_token.ASKED).replace("sysctlbyname(", "fake_version(")
    (tmp_path / "a.cpp").write_text('''#include <cstdio>
#include <cstdlib>
#include <cstring>
struct ggml_metal_device_props { bool has_tensor, has_simdgroup_mm; int gpu_family; };
typedef void * ggml_metal_device_t;
struct Device { void * context; };
#define GGML_BACKEND_DL_IMPL(name)
static ggml_metal_device_props chip = {false, true, %d};
static const ggml_metal_device_props * ggml_metal_device_get_props(ggml_metal_device_t) { return &chip; }
static int ggml_backend_metal_reg() { return 0; }
static Device * ggml_backend_reg_dev_get(int, int) { static Device d; return &d; }
static int fake_version(const char *, void * to, size_t * size, void *, size_t) { return std::snprintf((char *) to, *size, "%s") < 0; }
''' % (family, version) + text + '\nint main() { std::printf("%d %d %d %d", mp_m2_part(nullptr, "STEP"), mp_m2_chip(&chip), mp_m2_on("Q4ROWS"), mp_m2_notice() != nullptr); }')
    subprocess.run(["clang++", "-std=c++17", tmp_path / "a.cpp", "-o", tmp_path / "a"], check=True)
    env = {k: v for k, v in os.environ.items() if not k.startswith("MP_")} | ({"MP_M2_UNIT": unit} if unit else {})
    out = subprocess.run([tmp_path / "a"], check=True, capture_output=True, text=True, env=env).stdout
    assert out == f"{expected} {expected} {expected} {int(family == 8 and not expected)}"


def test_the_worker_reports_the_notice_in_its_first_line():
    cpp, _ = build.one_token.worker_sources()
    assert 'dlsym(RTLD_DEFAULT, "mp_m2_notice")' in cpp
    assert 'send({{"protocol",2},{"notice",said ? Json(said) : Json(nullptr)},' in cpp
