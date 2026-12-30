"""The Neural Engine's share of Muse's feed-forward products: Core ML on the CPU, neither the GPU nor the Neural Engine is used."""
import os
from pathlib import Path
import platform
import re
import subprocess

import numpy as np
import pytest

from validation.gguf import t_muse_ane, t_muse_layer, t_muse_share as share

np.seterr(all="ignore")


@pytest.fixture(scope="module")
def tool(tmp_path_factory):
    if platform.system() != "Darwin" or int(platform.mac_ver()[0].split(".")[0]) < 26:
        pytest.skip("8-bit inputs need macOS 26")
    folder = tmp_path_factory.mktemp("share")
    assert t_muse_ane.main(folder, "build").returncode == 0
    return folder


@pytest.mark.parametrize("columns, rows, tokens, pieces", [(512, 128, 1024, 1), (768, 64, 256, 3)])
def test_core_ml_gives_the_sums_of_whole_numbers(tool, columns, rows, tokens, pieces):
    r = np.random.default_rng(3)
    x, w = r.integers(-127, 128, (tokens, columns), np.int8), r.integers(-127, 128, (rows, columns), np.int8)
    x[1], w[2] = 0, 127
    x[3] = 127                  # the largest sum
    x.tofile(tool/"x"), w.tofile(tool/"w")
    done = subprocess.run([tool/"t_muse_ane", tool, "files"], input=f"{tool}/x {tool}/w {tool}/y\n", text=True, capture_output=True,
                          env=dict(os.environ, MP_CPU="1", MP_SHAPE=f"{columns},{rows}", MP_TOKENS=str(tokens), MP_PIECES=str(pieces)))
    assert done.returncode == 0 and "=NE" not in done.stdout and done.stdout.endswith("ms\n"), done.stdout + done.stderr
    got, exact = np.fromfile(tool/"y", np.float16).reshape(tokens, rows).astype(float)/share.UNIT, share.exactly(x, w)
    assert (got[1] == 0).all()
    # Core ML adds up in half on the CPU, which costs 0.4 to 0.8% here. The Neural Engine itself is measured by t_muse_share: 0.02%.
    assert np.sqrt(((got - exact)**2).mean()/(exact**2).mean()) < 1.2e-2


def test_the_largest_possible_sum_fits_in_half():
    """Every input and every weight at its limit, with the most columns of one product."""
    assert 127*127*19968*share.UNIT < np.finfo(np.float16).max


def test_large_columns_stay_out_of_the_whole_numbers():
    r = np.random.default_rng(4)
    x, w = r.standard_normal((128, 1024)), r.standard_normal((64, 1024))
    x[:, 77] *= 80
    codes, steps, large = share.prepare(x, 64)
    assert large[77] and large.sum() <= 64 and (codes[:, large] == 0).all() and np.abs(codes).max() == 127
    exact = x @ w.T
    error = lambda v: np.sqrt(((v - exact)**2).mean()/(exact**2).mean())
    assert error(share.product(x, w, 64, share.exactly)) < error(share.product(x, w, 0, share.exactly))/3


def test_kernels_for_a_part_of_the_rows():
    text = t_muse_layer.kernels()
    for name in ("unpack", "add", "middle", "matmul", "matmul_all"):
        assert text.count(f"kernel void kernel_mp_share_{name}(") == 1
    products = text[text.index("kernel void kernel_mp_share_matmul("):text.index("kernel void kernel_mp_share_middle(")]
    assert products.count("*more.x") == 6 and "*a.M +" not in products and "apart_matmul" not in products
    assert text.count("#ifdef") == text.count("#endif") == 1


def test_splits_and_names(tmp_path):
    for split in t_muse_layer.SPLITS.split(","):
        a, b = map(int, split.split(":"))
        assert a % 64 == b % 64 == 0 and a < 16384 and b < 6656


def test_layer_for_the_m4_needs_no_matrix_unit():
    from validation.gguf import t_muse_layer_m4 as m4
    text = m4.kernels()
    assert "tensor" not in text and "@" not in text and "HAS_TENSOR" not in text
    host = Path(m4.__file__).with_suffix(".mm").read_text()
    for name in re.findall(r'pipe\("(\w+)"\)', host):
        plain = {"kernel_mp_m2_product_64": "MP_M2_PRODUCT(8, 64)"}.get(name, name)
        assert plain in text, name
    for split in m4.SPLITS.split(","):
        rows = [int(v) for v in split.split(":")]
        assert all(v % 64 == 0 for v in rows) and rows[0] < 19968 and rows[1] < 6656


@pytest.mark.skipif("MP_TEST_METAL_SRC" not in os.environ, reason="needs the Metal sources of llama.cpp b13044")
def test_trial_build_gives_rows_to_the_neural_engine_only():
    from validation.gguf import build_modes, build_t_m2_prompt as m2, build_t_muse_share as trial
    folder = Path(os.environ["MP_TEST_METAL_SRC"])
    raw = {name: (folder/name).read_text() for name in trial.HASHES}
    fast, src = build_modes.patch_sources(raw, trial.BASE), trial.patch_sources(raw, trial.MODE)
    host, shader = src[trial.HOST], src[trial.MATMUL]
    assert "mp_pair_cpu, &cpu" not in host and host.count("mp_pair_start(enc, mp_share_run") == host.count("share.finish()") == 1
    for name in re.findall(r'run\((?:all \? )?"(kernel_mp_\w+)"', host):
        assert name in shader or name.endswith("_1") and name[:-2] in shader, name
    added = shader[len(fast[trial.MATMUL]):]
    assert added.count("#ifndef") == added.count("#endif") and "@" not in host[host.index("struct mp_share_steps"):host.index("static int mp_m2_encode(")]
    for (columns, rows), share_rows in trial.ROWS.items():
        assert share_rows % 64 == 0 and (rows - share_rows) % 32 == 0 and share_rows < rows and columns % 256 == 0
    with pytest.raises(ValueError):
        trial.patch_sources(raw, "other")
