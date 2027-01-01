"""The comparison of engines with stand-in servers of known speed. No GPU and no model."""
import json
import os
import sys
import time

import pytest

from metalport.gguf import backend, modes
from test_gguf_modes import build, gguf
from validation.gguf import compare_engines as ce

SERVER = """
import json, os, subprocess, sys, time
from http.server import BaseHTTPRequestHandler, HTTPServer
port, read, write, answer, pids = int(sys.argv[1]), float(sys.argv[2]), float(sys.argv[3]), sys.argv[4], sys.argv[5]
if answer == "broken": sys.exit(3)
helper = subprocess.Popen([sys.executable, "-c", "import signal, time; signal.signal(signal.SIGTERM, signal.SIG_IGN); time.sleep(60)"])
open(pids, "a").write(f"{os.getpid()} {helper.pid}\\n")
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def send(self, d):
        d = json.dumps(d).encode(); self.send_response(200); self.send_header("Content-Length", str(len(d))); self.end_headers(); self.wfile.write(d)
    def do_GET(self): self.send(dict(data=[dict(id="m")]))
    def do_POST(self):
        r = json.loads(self.rfile.read(int(self.headers["Content-Length"]))); n = len(r["messages"][0]["content"].split()); new = r["max_tokens"]
        if r.get("stream"):
            self.send_response(200); self.end_headers()
            def put(**d): self.wfile.write(b"data: " + json.dumps(dict(choices=[dict(delta=d)])).encode() + b"\\n\\n"); self.wfile.flush()
            put(role="assistant"); time.sleep(n/read + 1/write); put(content=""); put(reasoning_content=answer); time.sleep(0.05); put(content="end"); self.wfile.write(b"data: [DONE]\\n\\n"); return
        time.sleep(n/read + (new - 1)/write)
        self.send(dict(choices=[dict(message=dict(content=answer + r["messages"][0]["content"][:6]))], usage=dict(prompt_tokens=n, completion_tokens=new)))
HTTPServer(("127.0.0.1", port), H).serve_forever()
"""


def alive(pid):
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False


@pytest.fixture
def setup(tmp_path, monkeypatch):
    monkeypatch.setattr(backend, "check_binary", lambda *a, **k: None)
    monkeypatch.setattr(ce, "warnings", lambda: [])
    monkeypatch.setattr(ce, "gpu_busy", lambda: 0)
    monkeypatch.setattr(ce, "swap_mb", lambda: 0.0)
    monkeypatch.setattr(ce, "this_mac", lambda: dict(chip="Apple Test", gpu_cores=8, memory_gb=16, macos="26.0"))
    root = modes.install(build(tmp_path / "e", "exact"), build(tmp_path / "f", "fast"), tmp_path / "backend")
    model, draft = gguf(tmp_path / "secret-model.gguf"), tmp_path / "draft.gguf"
    draft.write_text("x")
    (tmp_path / "splash").mkdir()
    (tmp_path / "splash/release.json").write_text('{"version": "1.9.2"}')
    names = dict(gguf=str(model), draft=str(draft), splash_draft=str(tmp_path), uzu="owner/name", uzu_downloaded=False)
    file = tmp_path / "setup.json"
    file.write_text(json.dumps(dict(backend=str(root), splash=str(tmp_path / "splash"), uzu=sys.executable, models=dict(muse=names, qwen4=names))))
    return file


@pytest.fixture
def stand_ins(tmp_path, monkeypatch):
    """Read and write speed and answer of each arm."""
    script, pids = tmp_path / "server.py", tmp_path / "pids"
    script.write_text(SERVER)
    arms = {"llama": (4000, 1000, "a"), "metalport": (8000, 2000, "a"), "splash": (16000, 4000, "b")}
    monkeypatch.setattr(ce, "command", lambda setup, model, arm, home: ([sys.executable, script, "{port}", *arms[arm], pids], {}, None))
    return arms, pids


def start(setup, *more):
    out = setup.with_name("out.json")
    code = ce.main(["--setup", str(setup), "--out", str(out), "--models", "muse", "--arms", "llama", "metalport", "splash", "--rest", "0", "--words", "100", "200", "400", *more])
    return code, json.loads(out.read_text()) if out.exists() else None


def test_nothing_starts_without_permission(setup, stand_ins, capsys):
    assert start(setup) == (2, None)
    assert not stand_ins[1].exists() and "Nothing was started" in capsys.readouterr().out


def test_measures_the_known_speeds_and_cleans_up(setup, stand_ins, tmp_path):
    code, res = start(setup, "--use-gpu", "--rounds", "2")
    assert code == 0 and [v["arm"] for v in res["visits"]] == ["llama", "metalport", "splash", "metalport", "splash", "llama"]
    for v in res["visits"]:
        read, write, _ = stand_ins[0][v["arm"]]
        s = ce.speeds(v)
        assert 0.3*read < s["read400"] <= read and 0.4*write < s["code"] < 2.5*write, (v["arm"], s)     # wide, for busy test Macs
    text = (tmp_path / "out.md").read_text()
    assert "metalport: 22 of 22 answers equal llama.cpp's." in text and "SHOULD" not in text
    rows = [line for line in text.splitlines() if line.startswith(("| splash", "| metalport", "| llama"))]
    assert [r.split()[1] for r in rows] == ["splash", "metalport", "llama"]*2 and "1.00×" in rows[1]     # speeds, then first tokens
    left, end = [int(p) for p in stand_ins[1].read_text().split()], time.time() + 5     # macOS clears away a killed helper a moment later
    while any(map(alive, left)) and time.time() < end:
        time.sleep(0.05)
    assert not any(map(alive, left))
    assert res["versions"] == {"splash": "1.9.2"}
    # The results can be shared: names of files, but no folders, prompts or answers.
    assert str(tmp_path) not in json.dumps(res) + text and "lantern" not in json.dumps(res) and "number of this" not in json.dumps(res)


def test_a_stopped_run_goes_on_and_a_failure_is_repeated(setup, stand_ins, tmp_path):
    good = stand_ins[0]["splash"]
    stand_ins[0]["splash"] = (1, 1, "broken")
    code, res = start(setup, "--use-gpu", "--rounds", "1")
    assert code == 1 and [bool(v.get("rows")) for v in res["visits"]] == [True, True, False] and "splash: at least one round failed" in (tmp_path / "out.md").read_text()
    stand_ins[0]["splash"], first = good, res["visits"][:2]
    code, res = start(setup, "--use-gpu", "--rounds", "1")
    assert code == 0 and res["visits"][:2] == first and len(res["visits"]) == 3
    count = len(stand_ins[1].read_text().splitlines())
    assert start(setup, "--use-gpu", "--rounds", "1")[0] == 0 and len(stand_ins[1].read_text().splitlines()) == count


def test_other_settings_or_another_build_need_a_new_file(setup, stand_ins, tmp_path):
    start(setup, "--use-gpu", "--rounds", "1")
    with pytest.raises(SystemExit):
        start(setup, "--use-gpu", "--rounds", "1", "--words", "100", "200")
    (tmp_path / "backend/packed/metalport-engine").write_text("new")
    with pytest.raises(SystemExit):
        start(setup, "--use-gpu", "--rounds", "1")


def test_another_text_than_llama_cpp_is_shouted(setup, stand_ins, tmp_path):
    stand_ins[0]["metalport"] = (8000, 1000, "c")
    start(setup, "--use-gpu", "--rounds", "1")
    assert "metalport: 0 of 11 answers equal llama.cpp's. EXACT MODE SHOULD HAVE ALL EQUAL." in (tmp_path / "out.md").read_text()


def test_missing_files_and_downloads(setup, capsys, tmp_path):
    (tmp_path / "draft.gguf").unlink()
    assert ce.main(["--setup", str(setup), "--out", str(tmp_path / "o.json")]) == 2
    out = capsys.readouterr().out
    assert "muse, uzu: left out" in out and "would download it by itself" in out
    assert "muse, llama-draft: left out" in out and "qwen4, llama-draft: left out" not in out
    assert "muse: 3 rounds of llama, metalport, metalport-m2, splash" in out


def test_every_engine_gets_the_same_questions_and_none_shares_a_beginning():
    a, b = ce.questions([100, 200, 400], 0), ce.questions([100, 200, 400], 1)
    assert a == ce.questions([100, 200, 400], 0)
    heads = [text[:6] for _, text, _ in a + b]
    assert len(set(heads)) == len(heads) and all(h.isdigit() for h in heads)
    told = ce.filler(9600, 3).split(".")
    assert len(set(told)) == len(told)


def test_our_server_answers_and_the_m2_switch_reaches_the_worker(setup, tmp_path, monkeypatch):
    """The real command line and server, with a worker that answers with its switches."""
    monkeypatch.setenv("MP_M2_UNIT", "0")       # what the caller has set does not count
    worker = tmp_path / "backend/packed/metalport-engine"
    worker.write_text("""#!/bin/sh
echo '{"protocol":2,"vocab":8,"architecture":"exact"}'
while read line; do echo '{"text":"unit'$MP_M2_UNIT'","tokens":[1],"input_ids":[1,2],"finish_reason":"stop","stats":{"cache_n":0}}'; done
""")
    names = json.loads((tmp_path / "backend/packed/metalport-engine.json").read_text())
    (tmp_path / "backend/packed/metalport-engine.json").write_text(json.dumps({n: backend.sha(worker.with_name(n)) for n in names}))
    sites = tmp_path / "site"
    sites.mkdir()
    (sites / "sitecustomize.py").write_text("from metalport.gguf import backend; backend.check_binary = lambda *a, **k: None\n")
    config, got = json.loads(setup.read_text()), {}
    for arm in ("metalport", "metalport-m2"):
        cmd, env, cwd = ce.command(config, "muse", arm, tmp_path)
        env["PYTHONPATH"] += os.pathsep + str(sites)
        got[arm] = ce.visit(cmd, env, cwd, tmp_path / (arm + ".log"), [("x", "hello", 4)])["rows"][0]
    want = {k: ce.hashlib.sha256(t.encode()).hexdigest()[:16] for k, t in (("metalport", "unit"), ("metalport-m2", "unit1"))}
    assert {k: r["text"] for k, r in got.items()} == want
    assert "Test switches are set: MP_M2_UNIT=1" in (tmp_path / "metalport-m2.log").read_text() and "switches" not in (tmp_path / "metalport.log").read_text()


def test_drafting_commands(setup, tmp_path):
    config = json.loads(setup.read_text())
    text = lambda model, arm: " ".join(map(str, ce.command(config, model, arm, tmp_path)[0]))
    assert "--spec-draft-n-max 7" in text("muse", "llama-draft@7") and "draft-dflash2" in text("muse", "llama-draft") and "draft-mtp" in text("qwen4", "llama-draft")
    assert "--mode fast --allow-untested" in text("muse", "metalport-fast") and "--allow-untested" not in text("qwen4", "metalport-fast")
    assert "--plugin qwen4-mtp" in text("qwen4", "metalport-fast") and "draft-model" not in text("qwen4", "metalport-fast")
    dflash = text("qwen4", "metalport-dflash@5")
    assert "--plugin dflash2 --predictor draft --draft-model" in dflash and "--depth 5 --mode fast" in dflash and "--allow-untested" not in dflash
    assert "metalport-dflash" not in ce.ARMS["qwen4"] and "--depth" not in text("qwen4", "metalport-dflash")
    assert ce.missing(config, "qwen4", "metalport-dflash") is None
    assert all("--mode exact" in text("muse", arm) for arm in ("metalport", "metalport-m2", "metalport-draft")) and "per_layer_token_embd" not in text("muse", "llama")
    del config["models"]["qwen4"]["draft"]
    assert "DFlash2 GGUF" in ce.missing(config, "qwen4", "metalport-dflash") and ce.missing(config, "qwen4", "metalport-fast") is None


def test_splash_without_the_neural_engine(setup, tmp_path, monkeypatch):
    config = json.loads(setup.read_text())
    monkeypatch.setattr(ce, "splash_command", lambda *a: (["splash"], {"HOME": "x"}, tmp_path))
    assert ce.command(config, "muse", "splash", tmp_path) == (["splash"], {"HOME": "x"}, tmp_path)
    assert ce.command(config, "muse", "splash-gpu", tmp_path) == (["splash", "--disable-ane"], {"HOME": "x"}, tmp_path)
    assert ce.missing(config, "muse", "splash-gpu") is None and "splash-gpu" not in ce.ARMS["qwen4"]


def test_first_token_of_a_streamed_answer(setup, stand_ins, tmp_path):
    """The clock stops at the first visible text: not at the empty pieces before it, and not at the end."""
    code, res = start(setup, "--first", "--use-gpu", "--rounds", "2")
    assert code == 0 and res["first"] and len(res["visits"]) == 6
    for v in res["visits"]:
        read, _, _ = stand_ins[0][v["arm"]]
        rows = {x["name"]: x for x in v["rows"]}
        assert set(rows) == {"short-code", "short-json", "short-story", "first100", "first200", "first400"}
        assert all(x["done_ms"] - x["ms"] >= 45 for x in rows.values()) and 400/read <= rows["first400"]["ms"]/1e3 < 400/read + 0.1
    text = (tmp_path / "out.md").read_text()
    assert [r.split()[1] for r in text.splitlines() if r.startswith(("| splash", "| metalport", "| llama"))] == ["splash", "metalport", "llama"] and "400 words" in text
    with pytest.raises(SystemExit):         # another measurement needs another file
        start(setup, "--use-gpu", "--rounds", "1")


def test_one_token_requests_also_give_the_first_token(setup, stand_ins, tmp_path):
    start(setup, "--use-gpu", "--rounds", "1")
    text = (tmp_path / "out.md").read_text()
    table = text[text.index("Time to the first token"):].splitlines()[2:7]
    assert table[0].startswith("| Engine | Short question |") and table[2].split()[1] == "splash" and table[2].count(" s ") == 4


def test_the_load_of_the_last_engine_is_not_another_program(monkeypatch):
    seen = iter([98, 98, 0])
    monkeypatch.setattr(ce, "gpu_busy", lambda: next(seen))
    monkeypatch.setattr(ce.time, "sleep", lambda s: None)
    assert ce.still_busy() is False
    monkeypatch.setattr(ce, "gpu_busy", lambda: 60)
    assert ce.still_busy(limit=0) is True
