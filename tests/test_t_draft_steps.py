"""The comparison of ways to draft, with a stand-in for the engine. No model and no GPU."""
import os

import pytest

from validation.gguf import t_draft_steps as steps


def test_ways_become_settings():
    options, switches = steps.settings("dflash2,depth=7,MP_DRAFT_FIXED=1", "d.gguf")
    assert options == dict(plugin="dflash2", predictor="draft", draft_model="d.gguf", depth=7) and switches == {"MP_DRAFT_FIXED": "1"}
    assert steps.settings("direct", None) == ({}, {})
    for bad in ("dflash2", "other", "mtp,depth"):
        with pytest.raises(ValueError, match="Unknown way"):
            steps.settings(bad, None)


def test_rounds_turn_around_and_answers_are_compared(monkeypatch, capsys):
    order = []

    class Fake:
        capabilities = {"gpu_memory": 1.5}

        def __init__(self, model, backend, plugin="none", **_):
            self.drafts = plugin != "none"
            order.append(("draft" if self.drafts else "direct", os.environ.get("MP_DRAFT_FIXED")))

        def __enter__(self):
            return self

        def __exit__(self, *_):
            pass

        def generate(self, text, max_tokens):
            odd = self.drafts and "landlord" in text        # one answer rounds differently
            self.last_result = dict(tokens=[int(odd)] * max_tokens, stats=dict(widths={"4": 5} if self.drafts else {"1": 15}, decode_ms=100.0 if self.drafts else 300.0))

    monkeypatch.setattr(steps, "Engine", Fake)
    monkeypatch.delenv("MP_DRAFT_FIXED", raising=False)
    steps.main("--model m --draft d --backend new --texts held --rounds 2 --count 16 direct dflash2,MP_DRAFT_FIXED=1".split())
    out = capsys.readouterr().out
    assert order == [("direct", None), ("draft", "1"), ("draft", "1"), ("direct", None)] and "MP_DRAFT_FIXED" not in os.environ
    assert "new direct: 50.0 | shell 50 (15)" in out and "new dflash2,MP_DRAFT_FIXED=1: 150.0 | shell 150 (5)" in out
    assert "same answers 5/5 of 5" in out and "same answers 4/4 of 5" in out
