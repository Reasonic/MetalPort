"""Processor only: the plan and the settings of the question test for Qwen4. The questions themselves are tested in test_t_muse_questions.py."""
import json
from types import SimpleNamespace

import pytest

from validation.gguf import t_muse_questions as muse, t_qwen4_questions as qwen4


def test_only_one_arm_gets_the_neural_engine():
    env, layers = qwen4.setting("ne", "/s", "/f")
    assert env["MP_READ_NE"] == "1" and env["DYLD_LIBRARY_PATH"] == "/f" and layers == 99
    for arm, most in (("stock", 99), ("cpu", 40)):
        assert qwen4.setting(arm, "/s", "/f") == ({"DYLD_LIBRARY_PATH": "/s"}, most)


def test_a_step_stops_in_time_and_goes_on_later(tmp_path, monkeypatch):
    calls = []

    def ask(a, arm, cases):
        calls.append(len(cases))
        return [dict(right=True) for c in cases for _ in c["questions"]]

    monkeypatch.setattr(qwen4, "ask", ask)
    levels, a = {"register": [1]}, SimpleNamespace(out=tmp_path, end=0)
    assert qwen4.answers(a, "ne", "t", levels, 2, 10) is None and not calls
    a.end = 9e99
    assert len(qwen4.answers(a, "ne", "t", levels, 2, 10)) == 20 and calls == [5, 5]
    assert len(qwen4.answers(a, "ne", "t", levels, 2, 10)) == 20 and calls == [5, 5]        # kept
    with pytest.raises(SystemExit):
        qwen4.answers(a, "ne", "t", {"register": [2]}, 2, 10)


def test_the_plan_has_enough_questions_and_new_texts():
    assert qwen4.TEXTS*qwen4.ASKS*4 >= 600 and muse.LIMIT == 3.0
    assert muse.text("qwen4-main", 0)[1] != muse.text("main", 0)[1]


def test_an_arm_must_use_what_it_is_named_for(tmp_path, monkeypatch):
    monkeypatch.setattr(qwen4, "compile_tool", lambda *_: "tool")
    monkeypatch.setattr(qwen4.subprocess, "run", lambda *_, **__: SimpleNamespace(returncode=0, stdout="", stderr="MPTRACE READ 1 2 3 CPU 0 1\n"))
    with pytest.raises(SystemExit, match="0 products"):
        qwen4.ask(SimpleNamespace(stock="s", fast="f", source="x", out=tmp_path, model="m"), "ne", [])
