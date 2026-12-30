import os
import re
import subprocess
from pathlib import Path

import pytest

from validation.gguf import build_t_muse as muse, build_t_muse_trained as trained

needs_sources = pytest.mark.skipif("MP_TEST_METAL_SRC" not in os.environ, reason="needs the pinned Metal sources")


@pytest.fixture(scope="module")
def raw():
    return {name: (Path(os.environ["MP_TEST_METAL_SRC"])/name).read_text() for name in muse.HASHES}


@needs_sources
@pytest.mark.parametrize("mode", trained.MODES)
def test_builds_name_real_kernels_and_leave_no_mark(raw, mode):
    out = trained.patch_sources(dict(raw), mode)
    host, shader = out[trained.HOST], out[trained.MATMUL]
    ours = host[host.index("struct mp_muse_plan"):host.index(muse.EXTRA_HEAD)]
    names = re.findall(r'"(kernel_mp_\w+)"', ours)
    assert len(names) == (5 if "Mix" in mode else 3 if "Flat" in mode else 2) and all(f'host_name("{n}")' in shader or f"kernel void {n}(" in shader for n in names)
    assert not re.search(r"@[A-Z]+@", ours + shader) and "spike" not in ours and shader.count("#define PARTS") == shader.count("#undef PARTS") and "list" not in ours.replace("initializer_list", "")
    assert ours.count("{") == ours.count("}") and ("MPTRACE MUSE" in host) == mode.endswith("Audit")


@needs_sources
def test_token_changes_only_the_input_scale(raw):
    base = muse.patch_sources(dict(raw), "museWideWalk")
    out = trained.patch_sources(dict(raw), "museToken")
    assert {k for k in out if out[k] != base[k]} == {trained.MATMUL}
    assert out[trained.MATMUL].replace(trained.WHOLE, "").replace("const float limit = whole;", trained.LIMIT) == base[trained.MATMUL]


@needs_sources
def test_flat_buffers_follow_the_kernels(raw):
    """The order of the buffers in the host is the order of the arguments in the shader."""
    code, shader = trained.host_code(False), trained.patch_sources(dict(raw), "museFlat")[trained.MATMUL]
    want = {"inputs": ["x", "out", "steps"], "rows": ["w", "scales"], "matmul": ["w", "x", "steps", "dst", "scales"]}
    for part, names in want.items():
        head = shader.split(f"kernel void kernel_mp_flat_{part}(")[1].split(") {")[0]
        assert re.findall(r"(\w+) \[\[buffer\([1-9]\)\]\]", head) == names
        sent = re.search(rf"start\({part}, \{{(.*?)\}}\);", code)[1].split(", ")
        assert [s.replace("at(plan.", "").rstrip(")") for s in sent] == [{"out": "inputs"}.get(n, n) if part == "inputs" else {"x": "inputs"}.get(n, n) for n in names]


@pytest.mark.parametrize("mode,want", [("museFlat", (1, 1, 1)), ("museFlat256", (16, 26, 78)), ("museFlat512", (8, 13, 39)), ("museFlat3328", (16, 2, 6))])
def test_parts_divide_every_row(tmp_path, mode, want):
    code = trained.PLAN.replace("@WIDTH@", str(trained.WIDTH[mode]))
    (tmp_path / "a.cpp").write_text("#include <cstddef>\n#include <initializer_list>\n#include <cstdio>\nstruct ggml_tensor { long ne[4]; };\n" + code +
        "int main() { for (long k : {4096L, 6656L, 19968L}) { ggml_tensor w{{k}}; std::printf(\"%d \", mp_muse_parts(&w)); } }")
    subprocess.run(["clang++", "-std=c++17", tmp_path / "a.cpp", "-o", tmp_path / "a"], check=True)
    assert tuple(map(int, subprocess.check_output([tmp_path / "a"], text=True).split())) == want


@needs_sources
def test_mix_keeps_both_paths_apart(raw):
    out = trained.patch_sources(dict(raw), "museMix")[trained.HOST]
    assert out.count("mp_flat_encode(ctx, op) || mp_muse_encode(ctx, op)") == 1 and "std::max(mp_muse_extra(op), mp_flat_extra(op))" in out
    plans = re.findall(r"static bool (mp_\w+_plan_for)\(.*?return false;", out, re.S)
    assert plans.count("mp_flat_plan_for") == plans.count("mp_muse_plan_for") == 1
    assert out.count("w->ne[1] < 2*w->ne[0]") == 1 and out.index("w->ne[1] < 2*w->ne[0]") > out.index("mp_flat_plan_for")
