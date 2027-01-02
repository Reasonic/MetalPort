"""build_qwen4_read_models.sh makes the models that the engine loads, and they hold no weights. Runs on the processor only: neither the GPU nor the Neural Engine is used."""
import platform
import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCRIPT = ROOT / "validation/gguf/build_qwen4_read_models.sh"
LOADER = ROOT / "metalport/gguf/core/qwen4/neural.mm"


def numbers(pattern, file):
    return [int(n) for n in re.findall(r"\d+", re.search(pattern, file.read_text())[1])]


def test_same_sizes_as_the_engine():
    assert numbers(r"sizes=\(([\d ]+)\)", SCRIPT) == numbers(r"for \(const int rows : \{([\d, ]+)\}\)", LOADER)
    inputs, outputs = numbers(r"INPUTS = (\d+, OUTPUTS = \d+)", LOADER.with_suffix(".h"))
    assert f"MP_SHAPE={inputs},{outputs} " in SCRIPT.read_text()
    assert f"-{inputs}x{outputs}.mlmodelc" in SCRIPT.read_text()


@pytest.mark.skipif(platform.system() != "Darwin" or int(platform.mac_ver()[0].split(".")[0]) < 26, reason="INT8 inputs need macOS 26")
def test_builds_and_compares(tmp_path):
    def run(*folders):
        return subprocess.run(["zsh", SCRIPT, *folders], capture_output=True, text=True)

    first = run(tmp_path / "a")
    assert first.returncode == 0, first.stdout + first.stderr
    assert first.stdout.count("no weights") == 7
    again = run(tmp_path / "b", tmp_path / "a")
    assert again.returncode == 0, again.stdout
    assert "SOMETHING ELSE" not in again.stdout
    text = tmp_path / "a/read512-2048x12288.mlmodelc/model.mil"
    text.write_text(text.read_text().replace("0x1p-10", "0x1p-9", 1))
    changed = run(tmp_path / "b", tmp_path / "a")
    assert changed.returncode == 1
    assert "read512-2048x12288.mlmodelc: CALCULATES SOMETHING ELSE" in changed.stdout
