"""The worker of build_t_decode_quick: only the draft header and one include differ from the release worker, and it compiles."""
import subprocess
from pathlib import Path

import pytest

from validation.gguf import build_t_decode_quick as quick
from validation.gguf import build_t_decode_release as release

ROOT = Path(__file__).parents[1]
PIN = ROOT / ".cache/qwen4-bench/iq4-60/llama.cpp-b13044"


def test_only_the_switch_changes():
    cpp, header = quick.worker_sources("/pin")
    base, base_header = release.worker_sources()
    assert cpp.replace(quick.OPEN.replace("@SOURCE@", "/pin"), "") == base
    old, new = base_header.splitlines(), header.splitlines()
    lost = [line for line in old if line not in new]
    assert len(lost) == 2 and all("true,true" in line for line in lost)          # the switch for the last prompt piece, and after the first token
    assert header.count("select(") == 4                       # its definition, reset() and these two
    # The public calls stay for the first request and for requests without drafting.
    assert header.count("llama_set_embeddings_nextn_dev(target.ctx.get(),true)") == 1


def test_the_installed_worker_has_it():
    from validation.gguf import build_t_m2_decode as installed
    assert "select(true)" in installed.worker_sources("/pin")[1] and "select(" not in installed.worker_sources()[1]
    assert '#include "/pin/src/llama-context.h"' in installed.worker_sources("/pin")[0]


def test_a_request_without_drafting_ends_the_quick_state():
    body = quick.worker_sources("/pin")[1].split("void reset(bool enabled) override {")[1]
    assert body.index("if (enabled && ready)") < body.index("ready = false;") < body.index("llama_set_embeddings_nextn(") < body.index("ready = enabled && quick_on();")


@pytest.mark.skipif(not (PIN / "src/llama-context.h").exists(), reason="pinned source missing")
def test_worker_compiles(tmp_path):
    cpp, header = quick.worker_sources(PIN)
    (tmp_path / "engine.cpp").write_text(cpp)
    (tmp_path / "qwen4_mtp.h").write_text(header)
    for name in ("proposal_route.h", "engine_plugins.h", "chat_memory.h"):
        (tmp_path / name).write_bytes((ROOT / "metalport/gguf" / name).read_bytes())
    dirs = [f"-I{PIN / d}" for d in ("include", "common", "vendor", "vendor/sheredom", "ggml/include")]
    r = subprocess.run(["clang++", "-fsyntax-only", "-std=c++17", "-Wno-deprecated-declarations", *dirs, str(tmp_path / "engine.cpp")], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]
