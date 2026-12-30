"""museApart without a GPU: the kernel text runs on the CPU, and the host sends what the kernels expect."""
import os
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest

from validation.gguf import build_t_muse as muse, build_t_muse_apart as builds, build_t_muse_flat as flat, t_muse_flat as accuracy

needs_sources = pytest.mark.skipif("MP_TEST_METAL_SRC" not in os.environ, reason="needs the pinned Metal sources")
needs_clang = pytest.mark.skipif(not shutil.which("clang++"), reason="needs clang++")
HOST = builds.host_code(builds.COLUMNS["museApart"], False)
HOST_TILES = HOST
HOST_ALL = builds.host_code(builds.COLUMNS["museApartAll"], False, True)
HOST_ONCE = builds.host_code(builds.COLUMNS["museApartOnce"], False, True, True)


@pytest.fixture(scope="module")
def raw():
    return {name: (Path(os.environ["MP_TEST_METAL_SRC"])/name).read_text() for name in muse.HASHES}


@needs_sources
@pytest.mark.parametrize("mode", builds.MODES)
def test_builds_name_real_kernels_and_leave_no_mark(raw, mode):
    out = builds.patch_sources(dict(raw), mode)
    host, shader = out[builds.HOST], out[builds.MATMUL]
    ours = host[host.index("struct mp_muse_plan {"):host.index(muse.EXTRA_HEAD)]
    names = set(re.findall(r'"(kernel_mp_\w+)"', ours))
    assert len(names) == 10 and all(f'host_name("{n}")' in shader or f"kernel void {n}(" in shader for n in names)
    assert not re.search(r"@[A-Z]+@", ours + shader) and ours.count("{") == ours.count("}")
    assert ("MPTRACE MUSE" in host) == mode.endswith("Audit")
    once = "Once" in mode
    assert ("const bool all = false;" in ours) != ("All" in mode or once)
    assert ("const bool once = all;" in ours) == once and ("struct mp_muse_ready" in host) == once
    assert out[builds.CONTEXT].count("void * ggml_mp_muse_scratch(void * device, size_t bytes) {") == host.count('extern "C" void * ggml_mp_muse_scratch(') == once
    assert out[builds.CONTEXT].count("void * ggml_mp_scratch(void * device, size_t bytes) {") == 1
    assert "> 8192 ? {1} : {0};".format(*builds.COLUMNS[mode.removesuffix("Audit")]) in ours


def test_host_sends_the_buffers_in_the_order_of_the_arguments():
    other = {"codes": "inputs", "out": "inputs"}
    for part in ("sizes", "peaks", "pick", "inputs", "matmul", "join", "weights", "inputs_all", "matmul_all"):
        head = builds.KERNELS.split(f"kernel void kernel_mp_apart_{part}(")[1].split(") {")[0]
        want = re.findall(r"(\w+) \[\[buffer\([1-9]\)\]\]", head)
        assert re.findall(r"\[\[buffer\((\d)\)\]\]", head) == [str(i) for i in range(len(want) + 1)]
        sent = [s.replace("at(plan.", "").rstrip(")") for s in re.search(rf"start\({part.removesuffix('_all')}, \{{(.*?)\}}\);", HOST)[1].replace("all ? plan.weights : plan.list", "plan.weights" if "_all" in part else "plan.list").split(", ")]
        names = [other.get(n, n) for n in want]
        names = ["weights" if n == "apart" else n for n in names]
        if part.startswith("matmul"):
            names[names.index("x")] = "inputs"      # the product reads the codes, not the inputs of the model
        assert sent == names


@needs_sources
def test_once_has_the_kernels_of_all(raw):
    every, once = (builds.patch_sources(dict(raw), mode) for mode in ("museApartAll", "museApartOnce"))
    assert {name for name in every if every[name] != once[name]} == {builds.HOST, builds.CONTEXT}


@needs_clang
@pytest.mark.parametrize("HOST", [HOST, HOST_ALL, HOST_ONCE], ids=["tiles", "all", "once"])
def test_scratch_areas_are_large_enough_and_apart(tmp_path, HOST):
    """Every area is as large as what its kernel writes, for the shapes of Muse and for a last tile that is not full."""
    start = HOST.index("static bool mp_muse_plan_for")
    rule = HOST[HOST.index("    plan.inputs = "):HOST.index("    return true;", start)]
    (tmp_path / "a.cpp").write_text("""#include <cstddef>
#include <initializer_list>
#include <cstdint>
#include <cstdio>
#define GGML_PAD(x, n) (((x) + (n) - 1)/(n)*(n))
struct ggml_tensor { long ne[2]; };
static size_t ggml_nelements(const ggml_tensor * t) { return t->ne[0]*t->ne[1]; }
static size_t ggml_nbytes(const ggml_tensor * t) { return 4*ggml_nelements(t); }
""" + HOST[HOST.index("struct mp_muse_plan {"):HOST.index("static bool mp_muse_plan_for")] + """
int main() { for (long K : {4096L, 6656L, 19968L}) for (long M : {4096L, 6656L, 19968L}) for (long N : {128L, 129L, 2048L}) {
    ggml_tensor ws{{K, M}}, xs{{K, N}}, os{{M, N}}; const ggml_tensor * w = &ws, * x = &xs, * op = &os; mp_muse_plan plan;
""" + rule + """
    const size_t T = (N + 127)/128, C = mp_muse_columns(w), at[] = {0, plan.scales, plan.weights, plan.inputs, plan.large, plan.steps, plan.sizes, plan.classes, plan.bits, plan.list, plan.end};
    const size_t need[] = {size_t(4*M*N), size_t(4*M), """ + ("0" if HOST is HOST_TILES else "K <= 8192 ? size_t(M*C) : 0") + """, size_t(K*N), 2*N*C, size_t(8*N), size_t(4*N), 2*T*K, T*K/8, 4*T*C};
    if (plan.total != (""" + ("K <= 8192" if HOST is HOST_ONCE else "false") + """ ? plan.inputs : plan.end)) return 2;
    for (int i = 0; i < 10; ++i) if (at[i] % 256 || at[i] + need[i] > at[i + 1]) { std::printf("area %d, K %ld M %ld N %ld\\n", i, K, M, N); return 1; }
} }""")
    subprocess.run(["clang++", "-std=c++17", tmp_path / "a.cpp", "-o", tmp_path / "a"], check=True)
    done = subprocess.run([tmp_path / "a"], text=True, capture_output=True)
    assert done.returncode == 0, done.stdout


def host_part(name, code):
    """One build's host code for t_muse_host.cpp. The conditions on the tensors are left out, they need ggml."""
    head = "static bool mp_muse_plan_for(const ggml_tensor * op, mp_muse_plan & plan) {"
    rule = code[code.index("    plan.inputs = "):code.index("    return true;", code.index(head))]
    return (f"namespace {name} {{\nCONTEXT({builds.READY if 'mp_ready' in code else ''})\n" + code[code.index("struct mp_muse_plan {"):code.index(head)] + head +
            "\n    const auto * w = op->src[0], * x = op->src[1];\n" + rule + "    return true;\n}\n" + code[code.index("static bool mp_muse_encode("):] +
            "static size_t extra(const ggml_tensor * op) { mp_muse_plan plan; mp_muse_plan_for(op, plan); return plan.total - ggml_nbytes(op); }\n}\n")


@needs_clang
@pytest.mark.parametrize("edit,message", [
    (None, None),
    (("if (ready.x) ggml_metal_op_concurrency_reset(ctx);", ""), "without a barrier"),
    (("kept && i < idx; ++i", "false; ++i"), "calculated in another way"),       # inputs that a node has changed since
    (("kept = ready.x == x;", "kept = ready.x;"), "calculated in another way|not there"),       # the inputs of another product
    (("ctx->mp_ready.at : dst", "dst : dst"), "not there|without a barrier"),                # behind the output, as in All
])
def test_products_of_the_same_inputs_prepare_them_once(tmp_path, edit, message):
    once = HOST_ONCE
    if edit:
        assert once.count(edit[0]) == 1
        once = once.replace(*edit)
    (tmp_path / "host.inc").write_text(host_part("every", HOST_ALL) + host_part("once", once))
    subprocess.run(["clang++", "-std=c++17", "-w", f'-DHOST_FILE="{tmp_path / "host.inc"}"', Path(muse.__file__).with_name("t_muse_host.cpp"), "-o", tmp_path / "host"], check=True)
    done = subprocess.run([tmp_path / "host"], text=True, capture_output=True, timeout=60)
    assert (done.returncode != 0 and re.search(message, done.stdout)) if edit else done.returncode == 0, done.stdout


@needs_clang
@pytest.mark.parametrize("edit,good", [
    (None, True),
    (("(p%2*4) & 15", "(4 - p%2*4) & 15"), False),                       # the other column of the byte
    (("    apart += ulong(ra)*a.unused;\n", ""), False),                # every group of rows with the weights of the first
    (("top = max(top, classes[ulong(tile)*a.K + 32*j])", "top = classes[32*j]"), False),       # only the first tile counts
    (("2*lane + i%2", "lane + i%2*32"), False),                        # columns in their plain order
    (("int next = lane;", "int next = 0;"), False),                    # both threads of a row take the same entries
    (("steps[n] = float2(step, peak)", "steps[n] = float2(step, step)"), False),
])
def test_the_kernel_text_multiplies_correctly_on_the_cpu(tmp_path, edit, good):
    text = builds.KERNELS.replace("#ifdef GGML_METAL_HAS_TENSOR", "").replace("#endif", "")
    if edit:
        assert edit[0] in text
        text = text.replace(*edit)
    rows = flat.KERNELS[flat.KERNELS.index("template<int PARTS>\nkernel void kernel_mp_flat_rows"):flat.KERNELS.index("// One threadgroup of 32 for each token.")]
    (tmp_path / "kernel.inc").write_text(re.sub(r"\[\[[^\]]*\]\]", "", rows + text))
    run = " & ".join(f"apart({shape}, .02)" for shape in ("1024, 64, 128, 64", "1536, 128, 150, 64", "4096, 64, 200, 256", "1536, 128, 300, 64", "4096, 64, 200, 64"))
    run = run.replace("300, 64, .02", "300, 64, .02, true").replace("200, 64, .02", "200, 64, .02, true")
    subprocess.run(["clang++", "-std=c++20", "-O2", "-w", "-DAPART", f'-DKERNEL_FILE="{tmp_path / "kernel.inc"}"', f"-DRUN=({run})",
                    Path(muse.__file__).with_name("t_muse_cpu.cpp"), "-o", tmp_path / "cpu"], check=True)
    done = subprocess.run([tmp_path / "cpu"], text=True, capture_output=True, timeout=300)
    assert (done.returncode == 0) is good, done.stdout


def test_large_columns_no_longer_set_the_scale():
    rng = np.random.default_rng(2)
    x, w = rng.normal(size=(130, 1024)), rng.normal(size=(32, 1024))
    x[:, [5, 700]] *= 100
    x[3] = 0
    exact = x @ w.T
    error = lambda y: np.sqrt(((y - exact)**2).mean())
    assert set(np.flatnonzero(accuracy.picked(x[:128], 64))) >= {5, 700} and accuracy.picked(x[:128], 64).sum() <= 64
    assert error(accuracy.apart(x, w, 64)) < error(accuracy.rounded(x, 1) @ accuracy.rounded(w, 1).T)/5


def test_equal_columns_are_all_kept():
    """Whole classes are picked, so none fits when all columns look the same. The result is then plain flat."""
    x, w = np.ones((8, 1024)), np.random.default_rng(1).normal(size=(4, 1024))
    assert not accuracy.picked(x, 64).any()
    assert np.allclose(accuracy.apart(x, w, 64), accuracy.rounded(x, 1) @ accuracy.rounded(w, 1).T)
