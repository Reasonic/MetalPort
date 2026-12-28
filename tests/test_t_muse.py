import os
import shutil
import re
import subprocess
from pathlib import Path

import numpy as np
import pytest

from validation.gguf import build_t_decode_release as release
from validation.gguf import build_t_exact_prompt as prompt
from validation.gguf import build_t_muse as muse
from validation.gguf import t_muse_kernel as kernel

pytestmark = pytest.mark.filterwarnings("ignore:.*encountered in matmul")     # false alarms of NumPy with Accelerate
needs_sources = pytest.mark.skipif("MP_TEST_METAL_SRC" not in os.environ, reason="needs the pinned Metal sources")


@pytest.fixture(scope="module")
def raw():
    src = Path(os.environ["MP_TEST_METAL_SRC"])
    return {name: (src / name).read_text() for name in muse.HASHES}


def changed(a, b):
    return {name for name in a if a[name] != b.get(name)}


@needs_sources
def test_exact_mode_changes_only_the_allocation_of_wide_rows(raw):
    base = prompt.patch_sources(dict(raw), "exactAllRelease")
    out = muse.patch_sources(dict(raw), "museExact")
    assert changed(out, base) == {muse.FUSION}
    assert out[muse.FUSION].replace(muse.REPAIR, "") == base[muse.FUSION]
    # The widths are those the fold itself refuses. If the fold changes, the repair has to change with it.
    fold = " ".join(out[muse.FUSION].split("static bool mp_residual_norm_check")[1].split())
    assert "update->ne[0] < 128 || update->ne[0] > 2048 || update->ne[0] % 128" in fold
    assert "mp_width < 128 || mp_width > 2048 || mp_width % 128" in muse.REPAIR


@needs_sources
@pytest.mark.parametrize("build,mode", [(prompt, "exactAllRelease"), (release, "finalExactChain"), (release, "fastTileChain")])
def test_the_repair_fits_every_build_and_never_touches_a_width_that_folds(raw, build, mode):
    base = build.patch_sources({k: raw[k] for k in build.HASHES}, mode)
    out = muse.repair(dict(base))
    assert changed(out, base) == {muse.FUSION}
    assert out[muse.FUSION].replace(muse.REPAIR, "") == base[muse.FUSION]
    # Both width rules are read from the code itself and compared for every width.
    fold = out[muse.FUSION].split("static bool mp_residual_norm_check")[1]
    refuse = re.search(r"update->ne\[0\] < (\d+) \|\| update->ne\[0\] > (\d+) \|\|\s*update->ne\[0\] % (\d+)", fold)
    skip = re.search(r"mp_width < (\d+) \|\| mp_width > (\d+) \|\| mp_width % (\d+)", muse.REPAIR)
    def out_of(rule, width):
        low, high, step = map(int, rule.groups())
        return width < low or width > high or width % step != 0
    widths = range(1, 9000)
    assert [out_of(refuse, w) for w in widths] == [out_of(skip, w) for w in widths]
    assert not any(out_of(skip, w) for w in (128, 896, 1024, 1536, 2048)) and out_of(skip, 6656)


@needs_sources
def test_pair_uses_the_same_conditions_in_shader_and_host(raw):
    base = muse.patch_sources(dict(raw), "museExact")
    out = muse.patch_sources(dict(raw), "musePair")
    assert changed(out, base) == {muse.HOST, muse.MATMUL}
    assert out[muse.MATMUL].replace(muse.PAIR.replace("@LIMIT@", "8192"), "") == base[muse.MATMUL]
    assert "ne00 <= 8192" in out[muse.HOST]
    host = out[muse.HOST].split("const bool paired")[1].split(";")[0]
    assert "GGML_TYPE_Q4_K" in host and "ne00 >= 512 && ne01 >= 128 && ne11 >= 256" in host
    assert "K >= 512 && K <= @LIMIT@ && M >= 128 && N >= 256" in muse.PAIR


@needs_sources
@pytest.mark.parametrize("mode", muse.KINDS)
def test_fast_modes_add_one_path_and_name_real_kernels(raw, mode):
    base = release.patch_sources(dict(raw), "fastTileChain")
    out = muse.patch_sources(dict(raw), mode)
    assert changed(out, base) == {muse.HOST, muse.MATMUL, muse.FUSION}
    assert out[muse.MATMUL].startswith(base[muse.MATMUL])
    host, kind = out[muse.HOST], muse.KINDS[mode]
    for name in ("inputs", "matmul"):
        assert f'"kernel_mp_muse_{name}_{kind}"' in host and out[muse.MATMUL].count(f'host_name("kernel_mp_muse_{name}_{kind}")') == 1
    assert host.index("mp_muse_encode(ctx, op)) return 1") < host.index("mp_int8_encode(ctx, op)) return 1")
    assert "mp_muse_extra(op);" in host and "MPTRACE MUSE" not in host and "@" not in host.split("struct mp_muse_plan")[1].split("ggml_metal_op_mp_int8_extra")[0]
    added = out[muse.MATMUL][len(base[muse.MATMUL]):]
    assert ("uint4b_format" in added) == ("__HAVE_INT4B_FORMAT_TYPE__" in added) == (kind != "wide")
    assert "MPTRACE MUSE" in muse.patch_sources(dict(raw), mode + "Audit")[muse.HOST]


@needs_sources
def test_unknown_mode_is_refused(raw):
    with pytest.raises(ValueError):
        muse.patch_sources(dict(raw), "museFour")


@needs_sources
def test_joined_shader_has_no_local_include_left(raw, tmp_path):
    kernel.write(Path(os.environ["MP_TEST_METAL_SRC"]), tmp_path)
    for arm in kernel.ARMS:
        assert not re.search(r'^\s*#include "', (tmp_path / f"{arm}.metal").read_text(), re.M)


def block(scale, low, codes, d=0.01, dmin=0.07):
    """One Q4_K block from eight 6-bit scales and minimums."""
    s = np.zeros(12, np.uint8)
    for j in range(4):
        s[j] = scale[j] | (scale[j + 4] >> 4) << 6
        s[j + 4] = low[j] | (low[j + 4] >> 4) << 6
        s[j + 8] = (scale[j + 4] & 15) | (low[j + 4] & 15) << 4
    q = codes.reshape(4, 2, 32).astype(np.uint8)
    return np.array([d, dmin], np.float16).tobytes() + s.tobytes() + (q[:, 0] | q[:, 1] << 4).tobytes()


def test_the_block_check_finds_any_group_that_differs(tmp_path):
    body = muse.HOST_CODE.split("static bool mp_muse_even")[1].split("\n}\n")[0]
    (tmp_path / "even.cpp").write_text("#include <cstdint>\nextern \"C\" bool even" + body + "\n}\n")
    subprocess.run(["clang++", "-shared", "-O1", tmp_path / "even.cpp", "-o", tmp_path / "even.so"], check=True)
    import ctypes
    even = ctypes.CDLL(tmp_path / "even.so").even
    even.restype, even.argtypes = ctypes.c_bool, [ctypes.c_char_p]
    codes = np.zeros(256)
    for s, m in ((1, 1), (63, 0), (17, 42), (0, 63)):
        assert even(block([s]*8, [m]*8, codes))
        for j in range(8):
            for bit in (1, 16, 32):
                other = [s]*8
                other[j] ^= bit
                assert not even(block(other, [m]*8, codes))
                other = [m]*8
                other[j] ^= bit
                assert not even(block([s]*8, other, codes))


def packed_product(x, codes, d, m, kind):
    """The arithmetic of the two kernels for one block: x [N][256], codes [M][256], d and m [M]."""
    order = np.arange(256).reshape(4, 2, 32).transpose(0, 2, 1).reshape(256)
    v = x[:, order]                                              # x'[2j] = x[j], x'[2j + 1] = x[j + 32]
    raw = b"".join(block([1]*8, [1]*8, c)[16:] for c in codes)
    bytes_ = np.frombuffer(raw, np.uint8).reshape(-1, 128)
    q = np.stack([bytes_ & 15, bytes_ >> 4], -1).reshape(-1, 256).astype(np.int64)   # nibbles as the matrix unit reads them
    if kind == "half":
        r = v.astype(np.float16).astype(np.float64)
        return d*(r @ q.T) - m*r.sum(-1, keepdims=True)
    step = np.abs(v).max(-1, keepdims=True)/127
    r = np.clip(np.rint(v/step), -127, 127).astype(np.int64)
    total = r.sum(-1, keepdims=True)
    if kind == "byte":
        product = (r + 128) @ q.T
        assert np.abs(product).max() < 2**24                     # exact as FP32
        return step*(d*(product - 128*q.sum(-1)) - m*total)
    return step*(d*(r @ (q - 8).T) + (8*d - m)*total)


@pytest.mark.parametrize("kind,limit", [("half", 1e-3), ("byte", 1e-2), ("wide", 1e-2)])
def test_packed_product_equals_the_plain_one(kind, limit):
    rng = np.random.default_rng(3)
    x, codes = rng.normal(size=(40, 256)), np.clip(np.rint(rng.normal(7.5, 3, (32, 256))), 0, 15)
    d, m = rng.uniform(1e-3, 3e-3, 32), rng.uniform(1e-2, 2e-2, 32)
    plain = x @ (codes*d[:, None] - m[:, None]).T
    error = packed_product(x, codes, d, m, kind) - plain
    assert np.sqrt((error**2).mean()/(plain**2).mean()) < limit


def test_byte_and_wide_are_the_same_numbers():
    rng = np.random.default_rng(4)
    x, codes = rng.normal(size=(8, 256)), rng.integers(0, 16, (16, 256))
    d, m = rng.uniform(1e-3, 3e-3, 16), rng.uniform(1e-2, 2e-2, 16)
    assert np.allclose(packed_product(x, codes, d, m, "byte"), packed_product(x, codes, d, m, "wide"), rtol=0, atol=1e-12)


# Threads and plain loops stand in for the GPU. The INT8 kinds round to 1/127 of the largest input of a block, and the
# made-up inputs have one that is 40 times larger than the rest, so their error is larger.
@pytest.mark.skipif(not shutil.which("clang++"), reason="needs clang++")
@pytest.mark.parametrize("kind,limit,edit,good", [
    ("half", .001, None, True), ("byte", .05, None, True), ("wide", .05, None, True),
    ("half", .001, ("(p.scales[4] & 63)", "(p.scales[4] & 62)"), False),        # a wrong scale of the minimum
    ("byte", .05, ("simd_shuffle_xor(half_row, 1)", "half_row"), False),       # only half of each weight row in the shift
])
def test_the_kernel_text_multiplies_correctly_on_the_cpu(tmp_path, kind, limit, edit, good):
    text = muse.KERNELS.split("@INSTANCES@")[0].replace("@IF@", "").replace("@WEIGHTS@", muse.CODES if kind == "wide" else muse.PACKED)
    if edit:
        text = muse.replace_once(text, *edit)
    (tmp_path / "kernel.inc").write_text(re.sub(r"\[\[[^\]]*\]\]", "", text))
    two, one, out, name = muse.TYPES[kind]
    call = f'test<{two}, {one}, {out}, {name}>("{kind}", {{}}, {limit})'
    run = " & ".join(call.replace("{}", shape) for shape in ("1024, 128, 128", "1536, 64, 150"))
    subprocess.run(["clang++", "-std=c++20", "-O2", "-w", f'-DKERNEL_FILE="{tmp_path / "kernel.inc"}"', f"-DRUN=({run})",
                    Path(muse.__file__).with_name("t_muse_cpu.cpp"), "-o", tmp_path / "cpu"], check=True)
    done = subprocess.run([tmp_path / "cpu"], text=True, capture_output=True, timeout=300)
    assert (done.returncode == 0) is good, done.stdout


@pytest.mark.parametrize("n,m", [(16, 312), (16, 104), (5, 8), (4, 9)])
def test_the_walk_visits_every_tile_once(n, m):
    """slot -> rows slot % m and tokens slot / m, as in the shaders."""
    seen = {((y * n + x) % m, (y * n + x) // m) for y in range(m) for x in range(n)}
    assert seen == {(row, token) for row in range(m) for token in range(n)}


@needs_sources
def test_the_walk_changes_the_shader_only(raw):
    for mode, base in (("museWalk", "museExact"), ("musePairWalk", "musePair"), ("museWideWalk", "museWide")):
        a, b = muse.patch_sources(dict(raw), mode), muse.patch_sources(dict(raw), base)
        assert changed(a, b) == ({muse.MATMUL, muse.HOST} if mode == "musePairWalk" else {muse.MATMUL})      # no limit of the width
        assert "slot" in a[muse.MATMUL]


@needs_sources
def test_products_without_overlap_change_the_host_only(raw):
    a, b = muse.patch_sources(dict(raw), "musePairWalkAlone"), muse.patch_sources(dict(raw), "musePairWalk")
    assert changed(a, b) == {muse.HOST}
    new = [line for line in a[muse.HOST].splitlines() if "mp_alone" in line]
    assert len(new) == 3 and new[1].strip() == new[2].strip() == "if (mp_alone) ggml_metal_op_concurrency_reset(ctx);"
