"""Which engine answers in fast mode, and the way back to llama.cpp's. With stand-in workers, no GPU and no model."""

import argparse
import http.client
import json
import os
import re
import shutil
import threading
import time
from unittest.mock import patch

import pytest

from metalport import Engine
from metalport.gguf import backend, cli, modes, service
from metalport.gguf.engine import WORKER
from metalport.gguf.messages import Messages
from tests.test_gguf_modes import build, gguf

# It answers like the worker of our own engine: several requests at once, each with its number. A question "die" ends it in the middle of the answer.
OWN = '''#!/usr/bin/env python3
import json, os, sys, time
open(sys.argv[0] + ".starts", "a").write(json.dumps(dict(pid=os.getpid(), env={k: v for k, v in os.environ.items() if k.startswith("MP_")})) + "\\n")
BEGIN
print(json.dumps(dict(protocol=2, engine="own", vocab=8, architecture="muse-glimmer", turns=True, samples=True, stop_texts=True, cancel=True, alive="MP_ALIVE_MS" in os.environ)), flush=True)
for line in sys.stdin:
    q = json.loads(line)
    n = dict(request=q["id"]) if "id" in q else {}
    if "messages" not in q:
        continue
    if q["messages"][-1]["content"] == "die":
        print(json.dumps(dict(n, bytes=[111])), flush=True)
        sys.stderr.write("the chip gave up\\n")
        sys.exit(3)
    TURN
    print(json.dumps(dict(n, text="own", tokens=[1], input_ids=[1], stats=dict(cache_n=0), finish_reason="stop")), flush=True)
'''
MACS = {"M4 Max": ["Apple", "M4", "Max"], "M5": ["Apple", "M5"], "M2": ["Apple", "M2"], "M4": ["Apple", "M4"]}


def worker(path, begin="", turn=""):
    path.write_text(OWN.replace("BEGIN", begin).replace("TURN", turn))
    path.chmod(0o755)


def llama(path, name):
    """A stand-in for llama.cpp's worker that can have a separate draft model."""
    build(path, name)
    f = path / "packed" / WORKER
    f.write_text(f.read_text().replace('"stats":{}', '"stats":{"cache_n":0},"finish_reason":"stop"') + "# MP_DRAFT_MODEL\n")
    label = path / "packed" / (WORKER + ".json")
    label.write_text(json.dumps({**json.loads(label.read_text()), WORKER: backend.sha(f)}))
    return path


LINES = modes.OWN_LINES


def on(*which):
    """The lines of the release, with only these turned on."""
    return tuple((*line[:3], i in which) for i, line in enumerate(LINES))


@pytest.fixture
def made(tmp_path):
    """A backend with all three workers, a Muse model and a draft model, on an M4 Max with macOS 26."""
    with patch.object(backend, "check_binary"), patch("metalport.gguf.engine._chip", return_value=MACS["M4 Max"]), patch("metalport.gguf.engine._macos", return_value=26), patch.object(modes, "OWN_LINES", on(0, 1)):
        own = tmp_path / "c"
        (own / "kernels/muse").mkdir(parents=True)
        (own / "kernels/a.metal").write_text("a")
        (own / "kernels/muse/b.metal").write_text("b")
        (own / "libllama.1.1.1.dylib").write_text("x")
        (own / "libllama.1.dylib").symlink_to("libllama.1.1.1.dylib")
        worker(own / WORKER)
        root = modes.install(llama(tmp_path / "a", "exact"), llama(tmp_path / "b", "fast"), tmp_path / "backend", built_own=own)
        yield dict(root=root, own=own, model=gguf(tmp_path / "model.gguf", b"muse-glimmer", kind=14), draft=gguf(tmp_path / "draft.gguf", b"dflash2"), tmp=tmp_path)


def relabel(root):
    """After a wanted change, so that only the start can find it."""
    (root / "own" / modes.OWN_LABEL).write_text(json.dumps(dict(engine="own", sha256=modes._contents(root / "own"))))


def start(made, **options):
    return Engine(made["model"], backend=made["root"], **{**dict(context=32, mode="fast", predictor="draft", plugin="dflash2", draft_model=made["draft"]), **options})


def notes(made):
    """Where the stand-in notes its starts. Each start of an Engine checks the folder, so the tests take the notes away before the next one."""
    return made["root"] / "own" / (WORKER + ".starts")


def starts(made):
    return [json.loads(x) for x in notes(made).read_text().splitlines()] if notes(made).exists() else []


def gone(pid):
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return True
    return False


def test_our_own_engine_answers_where_it_was_tested(made):
    with start(made) as engine:
        assert (engine.engine_name, engine.engine_reason, engine.generate("x", max_tokens=1)) == ("metalport", None, "own")
        assert engine.notices == ["MetalPort's own engine answers."]
        assert engine.samples and engine.several and engine._chats_limit() == 0
        engine.chats_mb = None
        assert engine._chats_limit() == -1      # on an M5 too, where llama.cpp's keeps none by default


@pytest.mark.parametrize("chip, arch, kind, macos, own", [
    ("M4 Max", b"muse-glimmer", 14, 26, True), ("M5", b"muse-glimmer", 14, 26, True), ("M5", b"muse-glimmer", 14, 27, True),
    ("M5", b"muse-glimmer", 14, 15, False), ("M5", b"muse-glimmer", 14, 0, False), ("M5", b"muse-glimmer", 15, 26, False), ("M5", b"muse-glimmer", None, 26, False),
    ("M4 Max", b"qwen4exp", 30, 26, False), ("M5", b"qwen4exp", 30, 26, False), ("M4", b"muse-glimmer", 14, 26, False), ("M2", b"muse-glimmer", 14, 26, False)])
def test_only_tested_macs_models_and_systems(made, chip, arch, kind, macos, own):
    gguf(made["model"], arch, kind=kind)
    with patch("metalport.gguf.engine._chip", return_value=MACS[chip]), patch("metalport.gguf.engine._macos", return_value=macos), start(made) as engine:
        assert (engine.engine_name == "metalport", engine.generate("x", max_tokens=1)) == (own, "own" if own else "fast")
        if not own:
            assert not starts(made) and ("is not released yet" if (chip, arch) == ("M4 Max", b"qwen4exp") else "was not tested") in engine.engine_reason
            assert engine.notices == [f"llama.cpp's engine answers, not MetalPort's own: {engine.engine_reason}."]


def test_each_chip_and_model_is_turned_on_alone(made):
    assert [line[:3] for line in LINES] == [("M4 Max", "muse-glimmer", 14), ("M5", "muse-glimmer", 14), ("M4 Max", "qwen4exp", 30)] and all(type(line[3]) is bool for line in LINES)
    for turned in (None, 0, 1, 2):
        for i, (chip, arch, kind, _) in enumerate(LINES):
            gguf(made["model"], arch.encode(), kind=kind)
            with patch.object(modes, "OWN_LINES", on(turned)):
                why = modes.why_not_own(made["model"], chip, 26)
                assert (why is None) == (i == turned) and (why is None or "is not released yet" in why)
                assert "macOS" in (modes.why_not_own(made["model"], chip, 15) or "") or i != turned


@pytest.mark.parametrize("more, word", [
    (dict(plugin="none", predictor="direct", draft_model=None), "needs a separate DFlash2 draft model"), (dict(predictor="direct"), "needs a separate DFlash2 draft model"), (dict(depth=5), "depth"),
    (dict(cache_mb=64), "cache_mb"), (dict(shared_mb=64), "shared_mb"), (dict(draft_sure=0.5), "draft_sure"), (dict(batch=64), "batch")])
def test_settings_that_it_does_not_have_go_to_llama_cpp(made, more, word):
    with start(made, **more) as engine:
        assert (engine.engine_name, engine.generate("x", max_tokens=1)) == ("llama.cpp", "fast")
        assert word in engine.engine_reason and not starts(made)
    with pytest.raises(RuntimeError, match=word):
        start(made, fast_engine="metalport", **more)


def test_the_start_message_says_what_to_add(made):
    """Only where it helps: on another chip a draft model would not bring our own engine."""
    plain = dict(plugin="none", predictor="direct", draft_model=None)
    with start(made, **plain) as engine:
        assert engine.notices == ["llama.cpp's engine answers, not MetalPort's own: it needs a separate DFlash2 draft model. To get it, add --plugin dflash2 --predictor draft --draft-model FILE."]
    with patch("metalport.gguf.engine._chip", return_value=MACS["M2"]), start(made, **plain) as engine:
        assert "not tested" in engine.notices[0] and "--draft-model" not in engine.notices[0]


def test_kernels_that_this_mac_cannot_make_are_named(made):
    worker(made["root"] / "own" / WORKER)
    f = made["root"] / "own" / WORKER
    f.write_text(f.read_text().replace('engine="own",', 'engine="own", left_out=["muse/unit.metal", "a.metal"],'))
    relabel(made["root"])
    with start(made) as engine:
        assert engine.left_out == ["muse/unit.metal", "a.metal"]
        engine.capabilities["left_out"] = "muse/unit.metal, a.metal"        # as one text
        assert engine.left_out == ["muse/unit.metal", "a.metal"]
        engine.capabilities["left_out"] = ""
        assert engine.left_out == []
        engine.capabilities["left_out"] = ["muse/unit.metal", "a.metal"]
        assert engine.notices == ["MetalPort's own engine answers. Kernels that this Mac cannot make, so slower ways are used: muse/unit.metal, a.metal."]


def test_exact_mode_never_takes_it_and_switching_goes_both_ways(made):
    with start(made, mode="exact") as engine:
        assert (engine.engine_name, engine.generate("x", max_tokens=1), engine.notices, starts(made)) == ("llama.cpp", "exact", [], [])
        for mode, name, want in (("fast", "metalport", "own"), ("exact", "llama.cpp", "exact"), ("fast", "metalport", "own")):
            notes(made).unlink(missing_ok=True)
            engine.set_mode(mode)
            assert (engine.engine_name, engine.engine_reason, engine.generate("x", max_tokens=1)) == (name, None, want)
    with pytest.raises(ValueError, match="fast mode only"):
        start(made, mode="exact", fast_engine="metalport")


def test_by_hand(made):
    with start(made, fast_engine="llama.cpp") as engine:
        assert (engine.engine_name, engine.engine_reason, engine.notices, engine.generate("x", max_tokens=1)) == ("llama.cpp", None, [], "fast")
    assert not starts(made)
    with patch("metalport.gguf.engine._chip", return_value=MACS["M2"]), start(made, fast_engine="metalport") as engine:      # not on the list
        assert engine.generate("x", max_tokens=1) == "own"
    with pytest.raises(ValueError):
        start(made, fast_engine="other")


BAD = {
    "refuses": ('print(json.dumps(dict(error="not enough memory: 20 GB needed, 3 GB free")), flush=True); sys.exit(1)', "not enough memory: 20 GB needed, 3 GB free"),
    "says nothing": ("sys.stderr.write('no such kernel\\n'); sys.exit(1)", "no such kernel"),
    "is killed": ("os.kill(os.getpid(), 9)", "exited early"),
    "says something else": ("print('hello', flush=True)", ""),
    "says a number": ("print('5', flush=True)", ""),
    "says a list": ("print('[1]', flush=True)", "Incompatible"),
    "is another protocol": ('print(json.dumps(dict(protocol=3, engine="own")), flush=True)', "Incompatible"),
    "is llama.cpp's": ('print(json.dumps(dict(protocol=2)), flush=True)', "Incompatible"),
    "hangs": ("time.sleep(60)", "not ready after 1 seconds"),
    "hangs and says half a line": ("sys.stdout.write('{\"protocol\":2'); sys.stdout.flush(); time.sleep(60)", "not ready after 1 seconds"),
}


@pytest.mark.parametrize("case", BAD)
def test_if_it_does_not_start_llama_cpp_answers_and_says_why(made, case):
    begin, word = BAD[case]
    worker(made["root"] / "own" / WORKER, begin)
    relabel(made["root"])
    with patch("metalport.gguf.engine.OWN_START", 1 if "hangs" in case else 30):
        with start(made) as engine:
            assert (engine.engine_name, engine.generate("x", max_tokens=1)) == ("llama.cpp", "fast")
            assert engine.engine_reason and word in engine.engine_reason and engine.engine_reason in engine.notices[0]
            assert "\n" not in engine.engine_reason
            assert gone(starts(made)[0]["pid"])
        notes(made).unlink()
        with pytest.raises(RuntimeError, match="own engine did not start: .*" + re.escape(word)):
            start(made, fast_engine="metalport")
        assert len(starts(made)) == 1 and gone(starts(made)[0]["pid"])


def test_the_first_has_ended_before_the_second_starts(made):
    """Otherwise both would hold the model."""
    worker(made["root"] / "own" / WORKER, 'print(json.dumps(dict(error="no")), flush=True); time.sleep(2)')
    relabel(made["root"])
    order, real = [], Engine._start

    def watched(self, mode, prepared, own=False):
        order.append((own, [gone(s["pid"]) for s in starts(made)]))
        return real(self, mode, prepared, own)

    with patch.object(Engine, "_start", watched), start(made):
        assert order == [(True, []), (False, [True])]


@pytest.mark.parametrize("change, word", [
    (lambda own: (own / "kernels/a.metal").unlink(), "kernels/a.metal"), (lambda own: (own / "kernels/a.metal").write_text("b"), "kernels/a.metal"),
    (lambda own: (own / "kernels/new.metal").write_text("b"), "kernels/new.metal"), (lambda own: (own / "libllama.1.dylib").unlink(), "libllama.1.dylib"),
    (lambda own: (own / modes.OWN_LABEL).unlink(), "not part of this installation"), (lambda own: (own / modes.OWN_LABEL).write_text("[]"), "label"),
    (lambda own: (own / modes.OWN_LABEL).write_text("{"), ""), (lambda own: (own / WORKER).chmod(0o644), "")])
def test_damaged_files_are_found(made, change, word):
    change(made["root"] / "own")
    with start(made) as engine:
        assert (engine.engine_name, engine.generate("x", max_tokens=1)) == ("llama.cpp", "fast")
        assert engine.engine_reason and word in engine.engine_reason and not starts(made)


def test_files_of_macos_itself_do_no_harm(made):
    (made["root"] / "own/kernels/.DS_Store").write_text("x")
    with start(made) as engine:
        assert engine.engine_name == "metalport"


def test_damaged_files_of_llama_cpp_are_an_error_as_before(made):
    """Without the way back nothing starts."""
    (made["root"] / "fast/libllama.1.dylib").write_text("x")
    with pytest.raises(ValueError, match="label"):
        start(made)
    assert not starts(made)


def test_if_it_stops_that_answer_fails_and_llama_cpp_goes_on(made):
    with start(made) as engine:
        pieces = engine.stream("die", max_tokens=5)
        assert next(pieces) == "o"
        with pytest.raises(RuntimeError, match="the chip gave up"):
            list(pieces)
        assert engine.reopen() and not engine.reopen()
        assert (engine.engine_name, engine.generate("x", max_tokens=1)) == ("llama.cpp", "fast")
        assert "stopped while it ran" in engine.engine_reason and "the chip gave up" in engine.engine_reason
        engine.set_mode("exact")
        engine.set_mode("fast")         # a crash does not come again and again: it stays so until this Engine ends
        assert engine.engine_name == "llama.cpp" and "the chip gave up" in engine.engine_reason and len(starts(made)) == 1
    notes(made).unlink()
    with start(made) as engine:         # the next start of the program is another chance
        assert engine.engine_name == "metalport"


MEMORY = "a submission failed: Insufficient Memory (00000008:kIOGPUCommandBufferCallbackErrorOutOfMemory)"


@pytest.mark.parametrize("stream", (False, True))
def test_when_neither_engine_has_room_the_user_reads_it(made, capsys, stream):
    """Another large model is loaded: our own runs out of memory in an answer, and then llama.cpp's can't start either."""
    with start(made) as engine, service.make_server(engine, 0) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            f = made["root"] / "own" / WORKER
            own, other = f.read_text(), made["root"] / "fast" / WORKER
            engine.close()
            f.write_text(own.replace("the chip gave up", MEMORY))
            relabel(made["root"])
            engine._begin("fast", engine._prepare("fast"))
            status, text = chat(server, "die", stream=stream)
            assert service.NO_ROOM in text and "kIOGPU" not in text and status == (200 if stream else 503)
            whole = other.read_text()
            with patch.object(engine, "_prepare", lambda mode, untested=False, real=engine._prepare: (real(mode, untested), other.write_text("#!/bin/sh\necho no buffer >&2\nexit 1\n"))[0]):
                status, text = chat(server, "x", stream=stream)
            assert status == 503 and json.loads(text)["error"]["message"] == service.NO_ROOM
            assert "no buffer" in capsys.readouterr().err         # the technical reason is in the server's log
            # The other model has been ended: the same server answers again
            other.write_text(whole)
            status, text = chat(server, "x")
            assert status == 200 and engine.engine_name == "llama.cpp"
        finally:
            server.shutdown()


def test_other_faults_are_not_called_a_lack_of_memory(made):
    (made["root"] / "own" / WORKER).write_text("#!/bin/sh\nexit 1\n")
    relabel(made["root"])
    real = Engine._prepare

    def prepared(self, *a):
        try:
            return real(self, *a)
        finally:
            (made["root"] / "fast" / WORKER).write_text("#!/bin/sh\necho another fault >&2\nexit 1\n")
    with patch.object(Engine, "_prepare", prepared), pytest.raises(RuntimeError, match="another fault") as e:
        start(made)
    assert service.NO_ROOM not in str(e.value)


def test_by_hand_it_starts_again_after_a_stop(made):
    with start(made, fast_engine="metalport") as engine:
        with pytest.raises(RuntimeError):
            engine.generate("die", max_tokens=5)
        notes(made).unlink()
        assert engine.reopen() and engine.engine_name == "metalport" and engine.generate("x", max_tokens=1) == "own" and len(starts(made)) == 1


def test_its_own_core_ml_models(made):
    """Qwen4's have names that llama.cpp's engine uses for others. Each engine gets its own set, and a changed model is found."""
    fast, more = made["root"] / "fast/share", made["tmp"] / "more"
    for f, text in ((fast / "6656x19968.mlmodelc/model.mil", "muse"), (fast / "m5/6656x19968.mlmodelc/model.mil", "muse m5"), (fast / "read640-2048x12288.mlmodelc/model.mil", "old"), (fast / "read640-2048x12288.mlmodelc/left", "over"),
                    (more / "read640-2048x12288.mlmodelc/model.mil", "new"), (more / "read512-2048x12288.mlmodelc/model.mil", "new 512")):
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(text)

    def texts(share):
        return {str(f.relative_to(share)): f.read_text() for f in share.rglob("*") if f.is_file()}

    def given(**options):
        with start(made, **options) as engine:
            assert engine.engine_name == "metalport"
            share = starts(made)[0]["env"].get("MP_SHARE")
        notes(made).unlink()
        return share
    before = texts(fast)
    assert given() == str(fast)                     # without a set of its own it takes the other's
    shutil.rmtree(made["root"] / "own")
    for bad in (made["tmp"] / "nothing", made["own"]):
        with pytest.raises(ValueError, match="Core ML"):
            modes.add_own(made["own"], made["root"], bad)
    modes.add_own(made["own"], made["root"], more)
    share = made["root"] / "own/share"
    assert texts(fast) == before and texts(share) == {"6656x19968.mlmodelc/model.mil": "muse", "m5/6656x19968.mlmodelc/model.mil": "muse m5",
                                                      "read640-2048x12288.mlmodelc/model.mil": "new", "read512-2048x12288.mlmodelc/model.mil": "new 512"}
    assert given() == str(share)
    with patch("metalport.gguf.engine._macos", return_value=15):
        assert given(fast_engine="metalport") is None           # the Neural Engine only from macOS 26 on, as before
    with patch("metalport.gguf.engine._chip", return_value=MACS["M5"]):
        assert given(fast_engine="metalport") == str(share / "m5")
    (share / "read512-2048x12288.mlmodelc/model.mil").write_text("damaged")
    with start(made) as engine:
        assert engine.engine_name == "llama.cpp" and "read512" in engine.engine_reason


def test_missing_core_ml_models_are_named(made):
    """Otherwise long prompts would only be slower, and nobody would know why. With Muse, or where the Neural Engine isn't used, nothing is said."""
    share, f = made["root"] / "own/share", made["root"] / "own" / WORKER
    share.mkdir()
    plain = f.read_text()
    for name in modes.OWN_MODELS[:3]:
        (share / name).mkdir()
    for says, more, want in (("", (), 0), ("off, no long-prompts.txt", (), 0), ("prompts from 600 tokens, by long-prompts.txt", (), 1), ("prompts from 600 tokens, by long-prompts.txt", modes.OWN_MODELS[3:], 0)):
        for name in more:
            (share / name).mkdir()
        f.write_text(plain.replace("vocab=8", f"vocab=8, neural_engine={says!r}"))
        relabel(made["root"])
        with start(made) as engine:
            assert engine.engine_name == "metalport"
            said = [n for n in engine.notices if "Neural Engine" in n]
        assert len(said) == want and all("4 of its 7 Core ML models" in n and "more slowly" in n for n in said)
        notes(made).unlink()


def test_what_reaches_it_from_the_environment(made):
    with patch.dict("os.environ", {"MP_M2_UNIT": "1", "MP_KERNELS": "/elsewhere", "MP_TURN_MS": "9", "MP_SHARE": "/elsewhere"}), start(made) as engine:
        env = starts(made)[0]["env"]
        assert env == {"MP_DRAFT_MODEL": str(made["draft"]), "MP_TURN_MS": "9", "MP_ALIVE_MS": "2000"}
        assert "Test switches are set: MP_TURN_MS=9" in engine.notices


def ask(server, method, path, body=None):
    c = http.client.HTTPConnection("127.0.0.1", server.server_port, timeout=30)
    try:
        c.request(method, path, json.dumps(body) if body else None, {"Content-Type": "application/json"} if body else {})
        r = c.getresponse()
        return r.status, r.read().decode()
    finally:
        c.close()


def chat(server, text, **more):
    return ask(server, "POST", "/v1/chat/completions", dict(messages=[dict(role="user", content=text)], max_tokens=5, **more))


@pytest.fixture
def served(made):
    with start(made) as engine, service.make_server(engine, 0) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            yield server
        finally:
            server.shutdown()


def test_the_server_says_who_answers_and_goes_on_after_a_stop(served, capsys):
    said = lambda answer: (answer[0], json.loads(answer[1])["choices"][0]["message"]["content"])
    assert json.loads(ask(served, "GET", "/v1/engine")[1]) == dict(object="engine", engine="metalport", mode="fast", reason=None, left_out=[], switched_off=[], hangs=0, message=None)
    assert said(chat(served, "x", temperature=0.5)) == (200, "own")
    status, text = chat(served, "die", stream=True)
    assert "error" in text and "[DONE]" not in text and "fast" not in text
    # Many at once: the first starts llama.cpp's, and all others get its answer too.
    got = []
    threads = [threading.Thread(target=lambda: got.append(said(chat(served, "x")))) for _ in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert got == [(200, "fast")] * 6
    now = json.loads(ask(served, "GET", "/v1/engine")[1])
    assert now["engine"] == "llama.cpp" and "the chip gave up" in now["reason"] and now["message"]["text"] == "the chip gave up" and now["switched_off"] == []
    status, text = chat(served, "x", temperature=0.5)        # llama.cpp's takes the best token only
    assert status == 400 and "temperature" in text
    err = capsys.readouterr().err
    assert "The engine had stopped. Now llama.cpp answers. MetalPort's own engine does not: it stopped while it ran" in err
    assert err.splitlines().count("MetalPort's own engine: the chip gave up") == 1


@pytest.fixture
def talks(made):
    """A worker that writes while it starts and at the questions "off" and "flood"."""
    worker(made["root"] / "own" / WORKER, "sys.stderr.write('a.metal is left out\\n')", """
    said = q["messages"][-1]["content"]
    if said == "off":
        sys.stderr.write("the Neural Engine failed twice\\x1b[2J\\n\\nhalf a li"); sys.stderr.flush(); time.sleep(0.1); sys.stderr.write("ne\\n"); sys.stderr.flush()
        n["switched_off"] = ["Neural Engine"]
    if said == "flood":
        sys.stderr.write("".join("line %d\\n" % i for i in range(500)))""".strip())
    relabel(made["root"])
    return made


def until(true, seconds=10):
    end = time.monotonic() + seconds
    while not true():
        assert time.monotonic() < end
        time.sleep(0.01)


def test_what_it_reports_while_it_runs_is_in_the_log_and_the_status(talks, capsys):
    mark, seen = "MetalPort's own engine: ", []

    def log():
        seen.extend(line[len(mark):] for line in capsys.readouterr().err.splitlines() if line.startswith(mark))
        return seen

    with start(talks) as engine, service.make_server(engine, 0) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            status = lambda: json.loads(ask(server, "GET", "/v1/engine")[1])
            until(lambda: log() == ["a.metal is left out"])     # from before there was a server
            assert status()["switched_off"] == [] and status()["message"]["text"] == "a.metal is left out"
            assert chat(server, "off")[0] == 200
            until(lambda: len(log()) == 3)
            assert seen == ["a.metal is left out", "the Neural Engine failed twice [2J", "half a line"]       # nothing that moves the cursor
            now = status()
            assert (now["engine"], now["switched_off"], now["message"]["text"]) == ("metalport", ["Neural Engine"], "half a line")
            assert re.fullmatch(r"\d{4}-\d\d-\d\dT\d\d:\d\d:\d\d[+-]\d\d:\d\d", now["message"]["time"])
            assert json.loads(chat(server, "flood")[1])["choices"][0]["message"]["content"] == "own"
            until(lambda: status()["message"]["text"] == "line 499")
            assert log()[3:] == [f"line {i}" for i in range(17)]
        finally:
            server.shutdown()
    assert log()[3:] == [*(f"line {i}" for i in range(17)), "483 more messages are left out here"]


@pytest.fixture
def silent(made):
    """A worker that says nothing more at "hang", works for two seconds at "long" and turns in circles as long at "circles". The watch is quick here."""
    worker(made["root"] / "own" / WORKER, turn="""
    said = q["messages"][-1]["content"]
    if said == "hang":
        print(json.dumps(dict(n, bytes=[111])), flush=True)
        time.sleep(60)
    if said == "pause":
        time.sleep(1)
    if said in ("long", "circles"):
        for i in range(20):
            print(json.dumps(dict(alive=i if said == "long" else 7)), flush=True)
            time.sleep(0.1)""".strip())
    relabel(made["root"])
    with patch.multiple("metalport.gguf.engine", NOTED=0.3, QUIET=1):
        yield made


@pytest.fixture
def watched(silent):
    with start(silent) as engine, service.make_server(engine, 0) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()
        try:
            yield server
        finally:
            server.shutdown()


def content(answer):
    return answer[0], json.loads(answer[1])["choices"][0]["message"]["content"]


def test_a_worker_that_goes_silent_is_ended_and_gets_one_more_chance(silent, watched, capsys):
    status = lambda: json.loads(ask(watched, "GET", "/v1/engine")[1])
    got = {}
    for turn, engine in ((1, "metalport"), (2, "llama.cpp")):
        began = time.monotonic()
        threads = [threading.Thread(target=lambda name, **more: got.update({name: chat(watched, "hang", **more)}), args=(name,), kwargs=more) for name, more in (("whole", {}), ("stream", dict(stream=True)))]
        for t in threads:
            t.start()
        for t in threads:
            t.join(20)
        assert 1 <= time.monotonic() - began < 6
        assert got["whole"][0] == 500 and "stopped answering" in got["whole"][1]        # nobody waits for ever
        assert "stopped answering" in got["stream"][1] and "[DONE]" not in got["stream"][1]
        assert (status()["hangs"], status()["engine"]) == (turn, "metalport") and "no sign of life for 1 seconds with 2 open requests" in status()["message"]["text"]
        pid = starts(silent)[-1]["pid"]
        notes(silent).unlink()
        assert content(chat(watched, "x")) == (200, "own" if turn == 1 else "fast")
        assert status()["engine"] == engine and len(starts(silent)) == (turn == 1) and gone(pid)
    assert "twice within 10 minutes" in status()["reason"]
    err = capsys.readouterr().err
    assert err.count("so it is ended") == 2 and err.count("no sign of life for 0.3 seconds") == 2
    assert "The engine had stopped and was started again. Now metalport answers\n" in err and "Now llama.cpp answers. MetalPort's own engine does not: it gave no sign of life" in err


def test_who_works_for_long_is_left_alone_and_who_turns_in_circles_is_not(silent, watched):
    status = lambda: json.loads(ask(watched, "GET", "/v1/engine")[1])
    time.sleep(1.5)     # nobody asks, so silence is right
    assert content(chat(watched, "long")) == (200, "own") and status()["hangs"] == 0 and status()["message"] is None
    assert chat(watched, "circles")[0] == 500 and status()["hangs"] == 1


def test_time_in_which_the_server_was_halted_does_not_count(silent):
    """As when the whole Mac was: the clock is hours ahead all at once, while the worker is silent for a moment."""
    ahead, real = [0.0], time.monotonic
    clock = type("Clock", (), dict(monotonic=staticmethod(lambda: real() + ahead[0]), sleep=staticmethod(time.sleep)))
    with patch("metalport.gguf.engine.QUIET", 5), patch("metalport.gguf.engine.time", clock), start(silent) as engine:
        threading.Timer(0.5, lambda: ahead.__setitem__(0, 7200.0)).start()
        assert engine.generate("pause", max_tokens=5) == "own" and ahead[0] == 7200 and engine.hangs == 0


def test_a_worker_that_cannot_show_life_is_not_ended(silent):
    f = silent["root"] / "own" / WORKER
    f.write_text(f.read_text().replace('alive="MP_ALIVE_MS" in os.environ', "alive=False").replace("time.sleep(60)", "time.sleep(2)"))
    relabel(silent["root"])
    with start(silent) as engine:
        assert engine.generate("hang", max_tokens=5) == "own" and engine.hangs == 0


@pytest.mark.parametrize("options, again", [(dict(), 0), (dict(fast_engine="metalport"), 600)])
def test_silent_again_much_later_or_by_hand_it_still_gets_a_chance(silent, options, again):
    with patch("metalport.gguf.engine.AGAIN", again), start(silent, **options) as engine:
        for turn in (1, 2):
            with pytest.raises(RuntimeError, match="no sign of life"):
                engine.generate("hang", max_tokens=5)
            notes(silent).unlink()
            assert engine.reopen() and (engine.engine_name, engine.hangs, engine.generate("x", max_tokens=1)) == ("metalport", turn, "own")


def test_a_flood_is_named_once_a_minute():
    now, got = [0.0], []
    m = Messages(most=3, minute=60, clock=lambda: now[0])
    for i in range(5):
        m.add(f"early {i}")
    m.listen(got.append)
    assert got == ["early 0", "early 1", "early 2"] and m.check() == 60
    now[0] = 61.0
    assert m.check() is None and got[3:] == ["2 more messages are left out here"]
    m.add("x" * 5000)
    assert got[4] == "x" * 300 + "..." and m.check() is None
    m.end()
    assert len(got) == 5


def test_its_messages_hold_no_text_of_a_chat():
    """llama.cpp's chat parser writes what it cannot read to its log. That is turned off before anything else."""
    text = (modes.Path(__file__).parents[1] / "metalport/gguf/core/worker.cpp").read_text()
    main = text[text.index("int main("):]
    assert main.index("common_log_set_verbosity_thold(-1)") < main.index("llama_backend_init()")


def test_a_temperature_in_the_first_question_after_a_stop(served):
    """It was checked against the engine that is gone, so it must be refused, not overlooked."""
    chat(served, "die")
    status, text = chat(served, "x", temperature=0.5)
    assert status == 400 and "best token" in text


def test_install(made):
    root, own, tmp = made["root"], made["own"], made["tmp"]
    assert (root / "own/libllama.1.dylib").is_symlink() and modes.own(root) == (root / "own").resolve()
    with pytest.raises(ValueError, match="already"):
        modes.add_own(own, root)
    with pytest.raises(ValueError, match="build_own.sh"):
        modes.install(tmp / "a", tmp / "b", tmp / "other", built_own=tmp / "a")
    assert not (tmp / "other").exists()
    plain = modes.install(tmp / "a", tmp / "b", tmp / "plain")
    assert not (plain / "own").exists()
    with start(dict(made, root=plain)) as engine:       # an installation without it, like all until now
        assert engine.engine_name == "llama.cpp" and "not part of this installation" in engine.engine_reason
    from validation.gguf import install_own
    with start(dict(made, root=install_own.install(plain, own, tmp / "both"))) as engine:
        assert engine.engine_name == "metalport"
    (plain / "fast").rename(plain / "away")
    with pytest.raises(ValueError, match="way back"):
        modes.add_own(own, plain)


def test_command_line(made, capsys):
    parser = argparse.ArgumentParser()
    cli.arguments(parser)
    base = f"run --engine native --backend {made['root']} --model {made['model']} --prompt hey --tokens 1 --mode fast --plugin dflash2 --predictor draft --draft-model {made['draft']}"
    for more, want, said in (("", "own", "MetalPort's own engine answers."), (" --fast-engine llama.cpp", "fast", ""), (" --fast-engine metalport", "own", "MetalPort's own engine answers.")):
        notes(made).unlink(missing_ok=True)
        cli.run(parser.parse_args((base + more).split()))
        out = capsys.readouterr()
        assert (out.out.strip(), out.err.strip()) == (want, said)
    with pytest.raises(ValueError):
        cli.run(parser.parse_args("run --backend b --model m --prompt hey --fast-engine metalport".split()))


@pytest.mark.parametrize("context, given, sent, said", [
    (18432, None, -1, None), (18432, 0, 0, None), (18432, 2000, 2000, None), (18432, 810, 810, None), (18432, 100, 810, "up to 810 MiB instead of 100: one chat alone may need that at a context of 18432 tokens"),
    (2048, 100, 208, "up to 208 MiB instead of 100"), (80000, None, 1591, "up to 1591 MiB: one chat alone may need that at a context of 80000 tokens"), (80000, 0, 0, None), (80000, 1000, 1591, "up to 1591 MiB instead of 1000")])
def test_it_gets_enough_memory_for_one_chat(made, context, given, sent, said):
    """It refuses what can never fit, while llama.cpp's worker just keeps fewer chats. So no question that fits the context may meet a smaller limit, and who set one is told."""
    with start(made, context=context, chats_mb=given) as engine:
        assert engine._chats_limit() == sent
        assert [n for n in engine.notices if "MiB" in n] == ([] if said is None else [n for n in engine.notices if said in n]) and len(engine.notices) == 1 + bool(said)


def test_a_small_limit_for_chats_stays_with_llama_cpp(made):
    with start(made, context=18432, chats_mb=100, fast_engine="llama.cpp") as engine:
        assert engine.engine_name == "llama.cpp" and engine._chats_limit() == 100 and not [n for n in engine.notices if "MiB" in n]
