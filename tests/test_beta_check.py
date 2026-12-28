"""The check of a finished version, with a stand-in worker and the CPU. It must fail when anything differs."""
import json
import sys

import pytest

from metalport.gguf import backend, modes
from test_gguf_modes import build, gguf
from validation.gguf import beta_check

WORKER = """#!%s
import json, sys
print(json.dumps(dict(protocol=2, vocab=64)), flush=True)
lib = open(__file__.rsplit("/", 1)[0] + "/libggml-metal.1.dylib").read()
for line in sys.stdin:
    r = json.loads(line)
    if r.get("stream"):
        print(json.dumps(dict(bytes=[120])), flush=True)
    print(json.dumps(dict(text="x", tokens=[1], input_ids=[1], finish_reason="stop", scores_sha256="other" if "BAD" in lib else "same", stats=dict(cache_n=0, prompt_ms=2, decode_ms=1))), flush=True)
""" % sys.executable


@pytest.fixture
def run(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(backend, "check_binary", lambda *a, **k: None)
    monkeypatch.setattr("test_gguf_modes.SCRIPT", WORKER)
    monkeypatch.setattr(backend, "_complete", lambda *a: ([1], [1], "x"))
    monkeypatch.setattr(beta_check, "pytorch", lambda: dict(ok=True))
    stock = tmp_path / "stock"
    stock.mkdir()
    for lib in modes.BOUND[:2]:
        (stock / lib).write_text("stock")

    def run(name="exact", *more):
        root = modes.install(build(tmp_path / name, name), build(tmp_path / ("f" + name), "fast"), tmp_path / (name + "-out"), stock=stock)
        out = tmp_path / (name + ".json")
        code = beta_check.main(["--backend", str(root), "--model", str(gguf(tmp_path / "m.gguf")), "--out", str(out), *more])
        return code, json.loads(out.read_text()) if out.exists() else None
    return run


def test_it_passes_and_reports_no_paths(run, tmp_path):
    code, res = run("exact", "--use-gpu", "--soak", "0.01")
    assert code == 0 and res["ok"] and set(res["steps"]) == {"scores", "tokens", "server", "soak", "pytorch"}
    assert res["steps"]["soak"]["chats"] and res["steps"]["server"]["after_crash"]
    assert str(tmp_path) not in json.dumps(res) and beta_check.QUESTION not in json.dumps(res)


def test_it_does_not_touch_the_gpu_by_itself(run):
    assert run("exact") == (2, None)


def test_other_scores_fail(run):
    code, res = run("BAD", "--use-gpu")
    assert code == 1 and not res["steps"]["scores"]["ok"] and res["steps"]["scores"]["rows"][0]["same_tokens"] and res["steps"]["server"]["ok"]


def test_another_answer_than_llama_cpp_fails(run, monkeypatch):
    monkeypatch.setattr(backend, "_complete", lambda *a: ([1], [2], "x"))
    code, res = run("exact", "--use-gpu")
    assert code == 1 and not res["steps"]["tokens"]["ok"]


def test_a_part_can_be_repeated(run):
    code, res = run("exact", "--use-gpu", "--steps", "tokens")
    assert code == 0 and set(res["steps"]) == {"tokens"}


def test_the_cuda_script_runs_on_the_cpu():
    assert beta_check.pytorch("cpu")["ok"]
