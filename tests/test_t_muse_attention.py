import os
from pathlib import Path
import re
import shutil
import subprocess

import pytest

from validation.gguf import build_t_muse as muse
from validation.gguf import build_t_muse_attention as attention
from validation.gguf import t_muse_steps as steps
from validation.gguf.build_prefill import HOST
from validation.gguf.build_prefill_v2 import MATMUL

SRC = os.environ.get("MP_TEST_METAL_SRC")
GGUF = Path(attention.__file__).parent


def cpu_text(kernel):
    """The kernel without the parts that only a Metal compiler knows."""
    text = kernel.replace("#ifdef GGML_METAL_HAS_TENSOR", "").split("typedef decltype")[0]
    return re.sub(r"\[\[[^\]]*\]\]", "", text)


def run_on_cpu(tmp_path, kernel):
    (tmp_path / "kernel.inc").write_text(cpu_text(kernel))
    subprocess.run(["clang++", "-std=c++20", "-O2", f'-DKERNEL_FILE="{tmp_path / "kernel.inc"}"', GGUF / "t_muse_attention_cpu.cpp", "-o", tmp_path / "cpu"], check=True)
    return subprocess.run([tmp_path / "cpu"], text=True, capture_output=True, timeout=300)


@pytest.mark.skipif(not shutil.which("clang++"), reason="needs clang++")
def test_the_kernel_text_gives_the_right_attention_on_the_cpu(tmp_path):
    done = run_on_cpu(tmp_path, attention.KERNEL)
    assert done.returncode == 0, done.stdout + done.stderr


@pytest.mark.skipif(not shutil.which("clang++"), reason="needs clang++")
@pytest.mark.parametrize("line,wrong", [
    ("if (*moved == step)", "if (false)"),                              # older sums keep the old reference score
    ("if (use == 0) continue;", "if (use == 0) break;"),                # stops at the first masked block
    ("shared*a.nb22", "0*a.nb22"),                                      # values of the wrong key head
])
def test_the_cpu_run_notices_a_wrong_kernel(tmp_path, line, wrong):
    assert attention.KERNEL.count(line) == 1
    assert run_on_cpu(tmp_path, attention.KERNEL.replace(line, wrong)).returncode != 0


def test_memory_and_switch():
    assert attention.MEMORY <= 32768 and attention.MEMORY % 16 == 0
    assert 'std::getenv("MP_ATTN_SHARE")' in attention.CHECK
    assert set(steps.SHARED) <= set(attention.MODES)


@pytest.mark.parametrize("arm,want", [("museAttn", "1"), ("museExact", None)])
def test_the_steps_set_the_switch_for_the_worker(monkeypatch, tmp_path, arm, want):
    from metalport.gguf import engine
    seen = []
    monkeypatch.setattr(engine.Engine, "__init__", lambda self, *a, **k: seen.append(self._prepare("exact")))
    monkeypatch.setattr(engine.Engine, "_prepare", lambda self, *a: (tmp_path, {"HOME": "x"}, False))
    monkeypatch.setattr(engine.Engine, "__enter__", lambda self: self)
    monkeypatch.setattr(engine.Engine, "__exit__", lambda self, *a: None)
    with steps.load(tmp_path, arm, "model", 512):
        assert seen[0][1].get("MP_ATTN_SHARE") == want and seen[0][1]["HOME"] == "x"


@pytest.mark.skipif(not SRC, reason="set MP_TEST_METAL_SRC to ggml/src/ggml-metal of the pinned source")
@pytest.mark.parametrize("mode", attention.MODES)
def test_the_path_only_adds_code(mode):
    raw = {k: (Path(SRC) / k).read_text() for k in attention.HASHES}
    base = muse.patch_sources(dict(raw), attention.BASES[mode.removesuffix("Audit")])
    out = attention.patch_sources(dict(raw), mode)
    assert {k for k in out if out[k] != base.get(k)} == {HOST, MATMUL}
    assert out[MATMUL] == base[MATMUL] + attention.KERNEL
    kept = iter(out[HOST].splitlines())
    assert all(line in kept for line in base[HOST].splitlines())        # every old line is still there, in order
    assert ("MPTRACE SHARE" in out[HOST]) == mode.endswith("Audit")
