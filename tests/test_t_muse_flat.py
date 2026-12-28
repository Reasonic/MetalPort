"""The arithmetic of museFlat on the CPU: decoding of the blocks, and the 16-bit way to the common INT8 scale."""
import os
import re
import struct
import subprocess
from pathlib import Path

import numpy as np
import pytest

from validation.gguf import build_t_muse_few as few, build_t_muse_flat as builds, t_muse_flat as flat


def block(d, m, codes):
    """One Q4_K block whose eight groups share a scale and a minimum."""
    q = np.asarray(codes, np.uint8).reshape(4, 2, 32)
    return struct.pack("<ee", d, m) + bytes([1]*8 + [1 | 1 << 4]*4) + (q[:, 0] | q[:, 1] << 4).tobytes()


@pytest.fixture
def model(tmp_path):
    rng = np.random.default_rng(3)
    codes, d = rng.integers(0, 16, (6, 2, 256)), rng.uniform(.001, .004, (6, 2)).astype(np.float16)
    m = (d*rng.uniform(5, 10, (6, 2))).astype(np.float16)
    data = b"".join(block(d[r, b], m[r, b], codes[r, b]) for r in range(6) for b in range(2))
    name = b"blk.0.ffn_up.weight"
    head = b"GGUF" + struct.pack("<IQQ", 3, 1, 0) + struct.pack("<Q", len(name)) + name + struct.pack("<IQQIQ", 2, 512, 6, 12, 0)
    path = tmp_path / "one.gguf"
    path.write_bytes(head + bytes(-len(head) % 32) + data)
    return path, codes*d.astype(float)[..., None] - m.astype(float)[..., None], d.astype(float), m.astype(float), codes


def test_blocks_are_decoded(model):
    path, values, d, *_ = model
    w, steps = flat.Weights(path).rows("blk.0.ffn_up.weight", 6)
    assert np.array_equal(w, values.reshape(6, 512)) and np.array_equal(steps, d)


def test_the_kernel_rounds_like_the_accuracy_test(model):
    """(step*q + zero) >> 8 in 16 bits, as in kernel_mp_flat_matmul."""
    _, values, d, m, codes = model
    scale = np.maximum(np.abs(m), np.abs(15*d - m)).max(1)/127
    step, zero = np.rint(d/scale[:, None]*256), np.rint(128*256 + 128 - m/scale[:, None]*256)
    wide = codes*step[..., None] + zero[..., None]
    assert wide.min() >= 0 and wide.max() < 65536
    got = wide.astype(np.uint16)//256 - 128.
    assert np.abs(got).max() <= 127
    assert np.abs(got*scale[:, None, None] - values).max() <= .54*scale.max()


def test_scan_finds_the_row_that_differs(model, capsys):
    path, _, d, *_ = model
    flat.report_scan(path)
    out = capsys.readouterr().out
    ratio = d.max(1)/d.min(1)
    assert "blocks whose eight groups differ: 0" in out
    assert out.split("rows that differ most\n")[1].startswith(f"  blk.0.ffn_up.weight row {ratio.argmax()}: scales {ratio.max():.2f}")


def test_more_parts_are_never_much_worse():
    rng = np.random.default_rng(5)
    v = rng.normal(size=(8, 1024))*np.repeat([1, 1, 1, 30], 256)
    errors = [np.abs(flat.rounded(v, parts) - v).mean() for parts in (1, 2, 4)]
    assert errors[0] >= errors[1] >= errors[2]


def split(x, limit):
    """kernel_mp_spike_inputs and kernel_mp_spike_list: the step, the codes in their packed order, and the list."""
    step = min(np.abs(x).max(), limit*np.sqrt((x*x).mean()))/127
    q = np.rint(x/step).astype(int)
    order = np.arange(len(x)).reshape(-1, 2, 32).transpose(0, 2, 1).reshape(-1)       # columns j and j + 32 lie together
    packed = np.clip(q, -127, 127)[order]
    entries = []
    for at in np.flatnonzero(np.abs(packed) == 127):
        block, place = divmod(int(at), 256)
        column = block*256 + place//64*64 + place % 2*32 + place % 64//2
        if abs(q[column]) > 127:
            entries.append((block, (q[column] - (127 if q[column] > 0 else -127))*32768 + (5 << 8 | place)))
    return step, q, order, packed, entries


@pytest.mark.parametrize("limit", builds.LIMITS)
def test_codes_and_list_together_are_the_whole_steps(limit):
    rng = np.random.default_rng(limit)
    x = rng.normal(size=1024)
    x[[3, 40, 300, 777]] = 90, -35, 60, -11
    weights = rng.integers(-127, 128, 1024)
    step, q, order, packed, entries = split(x, limit)
    line = weights[order]
    above = 0
    for block, e in entries:
        assert e >> 8 & 127 == 5 and -2**31 <= e < 2**31
        above += (e >> 15)*line[block*256 + (e & 255)]
    assert len(entries) >= 3 and packed @ line + above == q @ weights


@pytest.mark.parametrize("limit", builds.LIMITS)
def test_the_list_cannot_overflow(limit):
    """The worst input has as many equal values just above the limit as the rms allows."""
    for columns in (1024, 6656, 19968):
        for count in (1, columns//limit**2 - 1, columns//limit**2, columns//limit**2 + 1, columns//4):
            x = np.zeros(columns)
            x[:count] = 1
            assert len(split(x, limit)[4]) <= columns//limit**2 + 1


@pytest.mark.skipif("MP_TEST_METAL_SRC" not in os.environ, reason="needs the pinned Metal sources")
@pytest.mark.parametrize("mode", builds.MODES)
def test_builds_name_real_kernels_and_leave_no_mark(mode):
    raw = {name: (Path(os.environ["MP_TEST_METAL_SRC"])/name).read_text() for name in builds.HASHES}
    out = builds.patch_sources(raw, mode)
    host, shader = out[builds.HOST], out[builds.MATMUL]
    code = builds.host_code(builds.LIMIT[mode.removesuffix("Audit")], "Audit" in mode)
    assert code in host and "@" not in code and "@INSTANCES@" not in shader
    for name in re.findall(r'"(kernel_mp_(?:spike|flat)\w+)"', code):
        assert f'host_name("{name}")' in shader or f"kernel void {name}(" in shader
    assert ("MPTRACE MUSE" in host) == ("Audit" in mode)


@pytest.mark.skipif("MP_TEST_METAL_SRC" not in os.environ, reason="needs the pinned Metal sources")
@pytest.mark.parametrize("mode", few.FIRST)
def test_few_rows_name_real_kernels(mode):
    raw = {name: (Path(os.environ["MP_TEST_METAL_SRC"])/name).read_text() for name in few.HASHES}
    out = few.patch_sources(raw, mode)
    assert f"x->ne[1] < {few.FIRST[mode]} " in out[few.HOST] and out[few.HOST].count("mp_few_encode(ctx, op)") == 1
    for name in re.findall(r'"(kernel_mp_few\w+)"', few.HOST_CODE):
        assert f'host_name("{name}")' in out[few.MATMUL]


@pytest.mark.skipif(not os.environ.get("MP_TEST_METAL_SRC"), reason="needs the shader sources of llama.cpp b13044")
@pytest.mark.parametrize("mode", few.CHECKS)
def test_route_for_checks(mode):
    root = Path(os.environ["MP_TEST_METAL_SRC"])
    out = few.patch_sources({name: (root / name).read_text() for name in few.HASHES}, mode)
    host = out[few.HOST]
    assert "x->ne[1] < 9 || x->ne[1] > 16" in host and "@" not in re.sub(r'@"|@autorelease', "", host.split("struct mp_few_plan")[1].split("size_t ggml_metal_op_mp_int8_extra")[0])
    assert "std::max(mp_muse_extra(op), mp_few_extra(op))" in host            # memory behind the output for both routes
    assert host.index("if (mp_few_encode(ctx, op)) return 1;") < host.index("if (mp_int8_encode(ctx, op)) return 1;")
    digits, matmul, _ = few.CHECKS[mode]
    for name in (digits, matmul):
        assert f'"{name}"' in host and f'host_name("{name}")' in out[few.MATMUL]


def test_row_scale_of_the_table(model, tmp_path):
    """The host's scale of a weight row is the one of the accuracy test."""
    path, _, d, m, _ = model
    code = few.CHECK_HOST[few.CHECK_HOST.index("static float mp_few_row_scale"):few.CHECK_HOST.index("struct mp_few_tables")]
    (tmp_path / "a.cpp").write_text("""#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
typedef uint16_t ggml_fp16_t;
static float ggml_fp16_to_fp32(ggml_fp16_t h) { __fp16 v; std::memcpy(&v, &h, 2); return v; }
""" + code + """int main(int, char ** v) { FILE * f = std::fopen(v[1], "rb"); uint8_t b[6*2*144]; std::fseek(f, -long(sizeof(b)), SEEK_END);
if (std::fread(b, 1, sizeof(b), f) != sizeof(b)) return 1; for (int r = 0; r < 6; ++r) std::printf("%.9g\\n", mp_few_row_scale(b + r*288, 2)); }""")
    subprocess.run(["clang++", "-std=c++17", tmp_path / "a.cpp", "-o", tmp_path / "a"], check=True)
    got = np.array(subprocess.run([tmp_path / "a", path], check=True, capture_output=True, text=True).stdout.split(), float)
    assert np.allclose(got, np.maximum(np.abs(m), np.abs(15*d - m)).max(1)/127, rtol=1e-6)
