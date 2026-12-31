"""The kernel for a draft's best tokens: its patch and its shader. The numbers are tested on a GPU with t_draft_top."""
import os
from pathlib import Path
import platform
import subprocess

import pytest

from validation.gguf import build_t_draft_top as top, t_draft_top as trial
from validation.gguf.build_prefill import HOST
from validation.gguf.build_prefill_v2 import MATMUL
from validation.gguf.t_shader_versions import TOOL, VERSIONS

RAW = os.environ.get("MP_TEST_METAL_SRC")


def test_the_patch_goes_first_and_leaves_the_rest():
    src = {HOST: "int ggml_metal_op_top_k(ggml_metal_op_t ctx, int idx) {\n    old();\n", MATMUL: "x"}
    out = top.apply(src)
    assert out[MATMUL] == "x" + top.KERNEL and src[MATMUL] == "x"
    assert out[HOST].endswith("    if (mp_draft_top(ctx, idx)) return 1;\n    old();\n") and "MP_DRAFT_TOP" in out[HOST]
    with pytest.raises(ValueError):
        top.apply({**src, HOST: "other"})


@pytest.mark.skipif(not RAW or platform.system() != "Darwin", reason="needs b13044 and Apple's compiler")
def test_the_shader_compiles_for_every_macos(tmp_path):
    text = trial.shader(Path(RAW) / "kernels")
    assert text.count("kernel void") == 2
    (tmp_path / "top.metal").write_text(text)
    (tmp_path / "tool.m").write_text(TOOL)
    subprocess.run(["clang", "-fobjc-arc", "-framework", "Foundation", "-framework", "Metal", tmp_path / "tool.m", "-o", tmp_path / "tool"], check=True)
    for version in VERSIONS:
        d = subprocess.run([tmp_path / "tool", *version.split("."), tmp_path / "top.metal"], capture_output=True, text=True)
        assert d.stdout.strip() == "2", d.stdout
