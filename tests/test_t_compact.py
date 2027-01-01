"""Q4_K weights without the repeated scales: the sources and the conversion. Nothing here uses the GPU."""
import os
from pathlib import Path
import platform
import subprocess

import numpy as np
import pytest

from validation.gguf import build_modes, build_t_compact as compact, build_t_muse_halves as halves
from validation.gguf.build_prefill import HOST
from validation.gguf.build_prefill_v2 import MATMUL

SOURCE = os.environ.get("MP_TEST_METAL_SRC")
needs_source = pytest.mark.skipif(not SOURCE, reason="needs the pinned Metal sources")
CONVERT = """#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <dispatch/dispatch.h>
#include <vector>
struct ggml_tensor { int64_t ne[4]; };
constexpr size_t mp_block = 144, mp_small = 132;
@CODE@
int main(int, char ** v) {
    const ggml_tensor t = {{atoi(v[1]), atoi(v[2]), 1, 1}};
    const size_t blocks = t.ne[0]/256*t.ne[1];
    std::vector<uint8_t> a(blocks*mp_block), b(blocks*mp_small), c(blocks*mp_block);
    if (std::fread(a.data(), 1, a.size(), stdin) != a.size()) return 3;
    if (!mp_compact_pack(&t, a.data(), b.data())) return 4;
    mp_compact_unpack(&t, b.data(), c.data());
    std::fwrite(b.data(), 1, b.size(), stdout);
    std::fwrite(c.data(), 1, c.size(), stdout);
}
"""


@pytest.fixture(scope="module")
def raw():
    names = {**build_modes.hashes("exactAllRelease"), **build_modes.hashes("fastTileChain"), **halves.HASHES}
    return {name: (Path(SOURCE) / name).read_text() for name in names}


@needs_source
def test_only_fast_mode_gets_the_layout(raw):
    exact = "".join(build_modes.patch_sources(raw, "exactAllRelease").values())
    plain, pieces = (build_modes.patch_sources(raw, "fastTileChain", pieces=v) for v in (False, True))
    assert "mp_compact_type" not in exact and "mp_compact_16" not in exact
    assert "mp_compact_names" in plain[compact.BACKEND] and "kernel_mp_share_unpack_compact" not in plain[MATMUL]
    for new, _ in compact.SHARE.values():
        assert pieces[MATMUL].count(f"kernel void {new}(") == 1 and f'"{new}"' in pieces[HOST]


@needs_source
def test_code_without_a_kernel_for_the_layout_reads_a_copy(raw):
    src = build_modes.patch_sources(raw, "fastTileChain", pieces=True)
    # The one function that gives out addresses returns the usual order. Only the places that ask for the new order get it.
    assert "if (mp_compact_is(t)) return mp_compact_plain(t);" in src[compact.DEVICE_M]
    host = src[HOST]
    # Three have no rule in their line and follow a check of the layout. Two are for the M5, see test_t_unit.
    half = "ggml_metal_encoder_set_buffer(enc, mp_compact_place(w), 1);"
    after = ("share.op = op; share.a = a; share.w = mp_compact_place(w);", "ggml_metal_encoder_set_buffer(ctx->enc, mp_compact_place(w), 1);", half)
    assert host.count("mp_compact_place(") == 10 and all(host.count(line) == 1 for line in after)
    # The third is for checks on the M4 Max (build_t_m4_half).
    takes = host[host.index("static bool mp_half_takes("):]
    assert "|| !mp_compact_checks(ctx->lib, op) ||" in takes[:takes.index(") return false;")]
    run = host.index("static int mp_half_encode(")
    assert run < host.index("if (!mp_half_takes(ctx, op)) return 0;", run) < host.index(half) < host.index("\n}\n", run)
    for line in host.splitlines():
        if "mp_compact_place(" in line:
            assert any(rule in line for rule in ("mp_compact_checks(lib, op) ?", "mp_compact_fits(op) ?", "small ?", "small || tiles ?", *after)), line
    names = "".join(src[f] for f in (compact.FEW, compact.ONE, compact.SHORT, MATMUL))
    for name in ("kernel_mp_compact_mv", "kernel_mp_compact_mm", *(compact.ROWS_NAME % (nt, rt) for nt in (1, 2, 4) for rt in (1, 2))):
        assert names.count(f'host_name("{name}")') == 1
    assert "block_q4_K" not in compact.rows() and "block_q4_K" not in compact.WEIGHTS


def test_it_is_off_without_the_switch_or_with_a_matrix_unit():
    for part in ("!props->has_tensor", '!std::strcmp(unit, "1")', '"COMPACT"', '"CHECKS"', '"token_embd"'):
        assert part in compact.TYPE


@pytest.fixture(scope="module")
def convert(tmp_path_factory):
    if platform.system() != "Darwin":
        pytest.skip("needs a Mac's compiler")
    folder = tmp_path_factory.mktemp("compact")
    code = compact.TYPE[compact.TYPE.index("// One scale and one minimum for all groups"):compact.TYPE.index("static const char * mp_compact_get_name(")]
    (folder / "convert.cpp").write_text(CONVERT.replace("@CODE@", code.rstrip().removesuffix("}")))
    subprocess.run(["clang++", "-std=c++17", "-O1", folder / "convert.cpp", "-o", folder / "convert"], check=True)
    return lambda blocks, k, m: subprocess.run([folder / "convert", str(k), str(m)], input=blocks.tobytes(), capture_output=True)


def blocks_of(n, scale, low, seed=1):
    r = np.random.default_rng(seed)
    b = np.zeros((n, 144), np.uint8)
    b[:, :2] = r.uniform(0.001, 0.02, n).astype(np.float16)[:, None].view(np.uint8)
    b[:, 2:4] = r.uniform(0.0003, 0.002, n).astype(np.float16)[:, None].view(np.uint8)
    b[:, 4:8] = (scale & 63 | (scale >> 4) << 6)[:, None]
    b[:, 8:12] = (low & 63 | (low >> 4) << 6)[:, None]
    b[:, 12:16] = (scale & 15 | (low & 15) << 4)[:, None]
    b[:, 16:] = r.integers(0, 256, (n, 128))
    return b


def values(b):
    """Scale and minimum of the first group of each block, from the file format's rules."""
    f = b[:, :4].copy().view(np.float16).astype(np.float64)
    return f[:, 0]*(b[:, 4] & 63), f[:, 1]*(b[:, 8] & 63)


def test_the_conversion_keeps_codes_and_scales(convert):
    k, m, r = 1024, 96, np.random.default_rng(3)
    a = blocks_of(k//256*m, np.ones(k//256*m, int), r.integers(1, 33, k//256*m))
    d = convert(a, k, m)
    assert d.returncode == 0
    n = len(a)*132
    small, back = np.frombuffer(d.stdout[:n], np.uint8).reshape(m, -1), np.frombuffer(d.stdout[n:], np.uint8).reshape(-1, 144)
    assert np.array_equal(small[:, :k//2].reshape(-1, 128), a[:, 16:]) and np.array_equal(back[:, 16:], a[:, 16:])
    pairs = small[:, k//2:].copy().view(np.float16).reshape(-1, 2)
    (scale, low), (scale2, low2) = values(a), values(back)
    assert np.array_equal(pairs[:, 0], scale) and np.array_equal(scale2, scale)         # Muse's scales stay exact
    assert np.array_equal(low2, pairs[:, 1]) and np.abs(low2/low - 1).max() <= 2**-11
    # All eight pairs of groups of the copy say the same.
    assert (back[:, 4:12] == 1).all() and (back[:, 12:16] == 0x11).all()


def test_blocks_with_several_scales_are_refused(convert):
    k, m = 512, 64
    ones = np.ones(k//256*m, int)
    for byte in (*range(4, 16),):
        a = blocks_of(k//256*m, ones, 5*ones)
        a[77, byte] ^= 1
        assert convert(a, k, m).returncode == 4, byte
