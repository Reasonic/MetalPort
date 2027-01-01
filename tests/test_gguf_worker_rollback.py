"""Rollback rows cost time on every recurrent step, so the worker adds them only for speculation."""
import subprocess
from pathlib import Path

import pytest

from metalport.gguf import engine
from validation.gguf import build_t_decode_release as release

FOLDER = Path(engine.__file__).parent
PIN = FOLDER.parents[1] / ".cache/qwen4-bench/iq4-60/llama.cpp-b13044"


@pytest.fixture(params=["plain", "release"])
def source(request):
    return (FOLDER / "engine.cpp").read_text() if request.param == "plain" else release.worker_sources()[0]


def test_direct_generation_starts_without_rollback_rows(source):
    assert "cp.n_rs_seq = hybrid && !late ? depth : 0;" in source
    start = source.index("        late = hybrid")
    rule = source[start:source.index(";", start)]
    # Draft plugins and Qwen4 keep the rows. A model without rollback support is never late, so max_depth stays 0 for it.
    for part in ("depth", "!params.load_mtp", 'arch != "qwen4exp"', "mp_arch_rolls_back(mp_arch_id(arch))"):
        assert part in rule
    assert "if (hybrid && !late) max_depth = " in source


def test_speculation_reserves_rows_before_the_context_is_used(source):
    run = source[source.index("Json Runtime::run("):]
    reserve = run.index('if (mode != "direct") reserve_rollback();')
    assert run.index('fallback = "no speculation budget"') < reserve
    for use in ("target.clear();", "cache.restore(", "target.submit(", "int(llama_n_rs_seq("):
        assert use not in run[:reserve]


def test_the_old_context_and_its_snapshots_go_first(source):
    body = source[source.index("    void reserve_rollback() {"):]
    body = body[:body.index("\n    }\n")]
    order = [body.index(x) for x in ("late = false", "cache = PrefixCache{}", "target.batch.reset()", "target.ctx.reset()", "target.init(")]
    assert order == sorted(order)


@pytest.mark.skipif(not (PIN / "include/llama.h").exists(), reason="pinned source missing")
def test_worker_compiles(tmp_path, source):
    (tmp_path / "engine.cpp").write_text(source)
    for name in ("proposal_route.h", "engine_plugins.h", "chat_memory.h", "qwen4_mtp.h"):
        (tmp_path / name).write_bytes((FOLDER / name).read_bytes())
    if source != (FOLDER / "engine.cpp").read_text():
        (tmp_path / "qwen4_mtp.h").write_text(release.worker_sources()[1])
    dirs = [f"-I{PIN / d}" for d in ("include", "common", "vendor", "vendor/sheredom", "ggml/include")]
    r = subprocess.run(["clang++", "-fsyntax-only", "-std=c++17", "-Wno-deprecated-declarations", *dirs, tmp_path / "engine.cpp"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-2000:]


def test_caches_are_cleared_after_the_answer(source):
    """Not before the next question, and never skipped twice."""
    cpp = source[0] if isinstance(source, tuple) else source
    loop = cpp[cpp.index("int main("):]
    sent = loop.index("send(runtime.run(req));")
    assert sent < loop.index("if (!runtime.now.ids.empty()) continue;") < loop.index("runtime.target.clear_ahead();") < loop.index("runtime.plugin->clear_ahead();")
    body = cpp[cpp.index("    void clear() {"):]
    assert body.index("if (tidy) { tidy = false; return; }") < body.index("llama_memory_clear(memory(), zeros);")
    assert "bool zeros = true;" in cpp and "target.wipe(!chats);" in cpp          # only kept chats go without the zeros
    made = cpp[cpp.index("ctx.reset(llama_init_from_model(model, params));"):]
    assert made.index("tidy = false;") < made.index("context creation failed")


def test_first_token_goes_out_before_mtp_reads(source):
    """Fast mode runs the last batch of a prompt once with MTP, and the first token is sent before the draft reads that batch."""
    assert source.index("plugin->read_once(rounded && !audit);") < source.index("plugin->prefill(input,pos,end);")
    header = (FOLDER / "qwen4_mtp.h").read_text()
    body = header[header.index("    double read_last("):header.index("    double prefill(")]
    assert body.count("target.submit(") == 1 and body.index("target.submit(ids,pos,n,1);") < body.index("scored();") < body.index("replay(ids,pos,n);")
    assert "if (once && tail) return read_last(" in header
    built = release.worker_sources()[1]
    body = built[built.index("    double read_last("):built.index("    double prefill(")]
    assert body.index("scored();") < body.index("if (rows) replay_rows(ids,pos,n);")
    # The draft's reading is reported apart and does not make the writing speed look lower.
    assert source.index("plugin->prefill(input,pos,end);") < source.index("draft_read_ms = head && first>=0 ? ms(decoding) : 0;") < source.index("double decode_ms=ms(decoding)-draft_read_ms;")
