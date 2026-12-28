"""The combined worker of build_modes.py must be able to draft from a separate GGUF. The other workers stay as they were."""
import shutil
import subprocess
from pathlib import Path

import pytest

from metalport.gguf import engine
from validation.gguf import build_draft_gate as gate
from validation.gguf import build_t_m2_decode as combined

PIN = Path(engine.__file__).parents[2] / ".cache/qwen4-bench/iq4-60/llama.cpp-b13044"


@pytest.mark.skipif(not (PIN / "include/llama.h").exists(), reason="pinned source missing")
@pytest.mark.parametrize("mode, drafts", [("release", True), ("draftgate", False)])
def test_which_worker_has_the_separate_draft(tmp_path, mode, drafts):
    cpp, header = combined.worker_sources() if drafts else gate.sources(mode)
    want = "ifndef" if drafts else "ifdef"
    (tmp_path / "engine.cpp").write_text(cpp + f"\n#{want} MP_SEPARATE_DRAFT\n#error wrong plugins\n#endif\n")
    (tmp_path / "qwen4_mtp.h").write_text(header)
    for name in gate.headers(mode):
        shutil.copy2(Path(engine.__file__).with_name(name), tmp_path)
    include = [f"-I{PIN / d}" for d in ("include", "common", "vendor", "vendor/sheredom", "ggml/include")]
    r = subprocess.run(["clang++", "-fsyntax-only", "-std=c++17", "-w", *include, tmp_path / "engine.cpp"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[:2000]
