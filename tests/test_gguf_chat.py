"""Chat answers in the worker and the local server against the pinned llama-server, on tiny made-up CPU models.

The models recite a script inside a real chat template, so an answer holds that model's own markup."""
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import urllib.request

import pytest

from metalport.gguf import service
from metalport.gguf.engine import Engine
from test_gguf_dflash2 import COSTS, LIBS, PIN, ROOT, LlamaServer, build_worker, needs_libs

needs_server = pytest.mark.skipif(not (LIBS / "llama-server").exists(), reason="official server missing")
MUSE = ["<|begin|>", "<|eot|>", "<|start|>", "<|message|>", "<|eom|>"]


def chain(*pieces):
    return [list(pair) for pair in zip(pieces, pieces[1:])]


# name: template, script, special tokens (start and end of text first). A prompt ends with the first piece of its script.
MODELS = {
    # Reasoning, then the answer. A character is cut into two tokens. The script then repeats its answer.
    "muse": ("muse-glimmer", chain("t", " to=self", "<|message|>", "A", "0xc3", "0xa9", ".", "<|eom|>", "<|start|>", "assistant", " to=user", "<|message|>"), MUSE),
    "muse-long": ("muse-glimmer", chain("t", " to=self", "<|message|>", "A", " word", " goes", ".\n", "A"), MUSE),       # reasoning without end
    "muse-direct": ("muse-glimmer", chain("t", " to=user", "<|message|>", "Yes", "<|eot|>"), MUSE),
    "muse-odd": ("muse-glimmer", chain("t", " to=nobody", "<|message|>", "Yes", "<|eot|>"), MUSE),
    "harmony": ("openai-gpt-oss-120b", chain("t", "<|channel|>", "analysis", "<|message|>", "Hm", "<|end|>", "<|start|>", "assistant", "<|channel|>"),
                ["<|startoftext|>", "<|return|>", "<|start|>", "<|message|>", "<|end|>", "<|channel|>"]),
    "qwen": ("Qwen3.5-4B", chain("\n", "Hm", "0xc3", "0xa9", "\n</think>\n\n", "Yes", " sir", "<|im_end|>"), ["<|endoftext|>", "<|im_end|>", "<|im_start|>"]),
}
HELLO = [dict(role="user", content="hi")]


@pytest.fixture(scope="module")
def folder(tmp_path_factory):
    folder = build_worker(tmp_path_factory.mktemp("chat"))
    for name, (template, script, special) in MODELS.items():
        subprocess.run([sys.executable, "-B", ROOT / "validation/gguf/t_draft_tiny.py", PIN / "gguf-py", "script", folder / f"{name}.gguf",
                        PIN / f"models/templates/{template}.jinja", json.dumps(dict(script=script, special=special))], check=True)
    return folder


@pytest.fixture(scope="module")
def pairs(folder):
    """Targets whose layers depend on all earlier text, and their drafts, with Muse Glimmer's chat template and two window sizes."""
    for window in (2048, 32):
        (folder / str(window)).mkdir()
        subprocess.run([sys.executable, "-B", ROOT / "validation/gguf/t_draft_tiny.py", PIN / "gguf-py", folder / f"{window}/target.gguf", folder / f"{window}/draft.gguf",
                        "6", "start", PIN / "models/templates/muse-glimmer.jinja", str(window)], check=True)
    return folder


class Chats:
    """Raw requests to a worker, with an audit of every score."""

    def __init__(self, folder, window=2048):
        env = {**os.environ, "MP_DRAFT_MODEL": folder / f"{window}/draft.gguf", "MP_DRAFT_COSTS": COSTS}
        self.p = subprocess.Popen([folder / "metalport-engine", folder / f"{window}/target.gguf", "4096", "15", "dflash2"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  stderr=subprocess.DEVNULL, env={k: str(v) for k, v in env.items()})
        json.loads(self.p.stdout.readline())

    def __call__(self, text, count=60, mode="direct", system=None, **extra):
        messages = ([dict(role="system", content=system)] if system else []) + [dict(role="user", content=text)]
        self.p.stdin.write(json.dumps(dict(messages=messages, max_tokens=count, predictor=mode, stop_eos=False, audit=True, **extra)).encode() + b"\n")
        self.p.stdin.flush()
        r = json.loads(self.p.stdout.readline())
        return dict(tokens=r["tokens"], scores=r["scores_sha256"], ids=r["input_ids"]), r["stats"]

    def send(self, **request):
        self.p.stdin.write(json.dumps(request).encode() + b"\n")
        self.p.stdin.flush()
        return json.loads(self.p.stdout.readline())

    def reset(self):
        self.send(reset=True)

    def read_ahead(self, mode="direct", rounded=True, **more):
        """Let the worker read the template's beginning, and wait until it has."""
        assert self.send(beginning=dict(predictor=mode, rounded=rounded, rest_ms=0, every_ms=20), **more) == {"beginning": True}
        time.sleep(0.5)

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.p.stdin.close()
        self.p.wait(10)


class Native(Engine):
    """The Python engine on a test worker. The checks of a real backend folder do not apply to it."""

    def __init__(self, folder, model, **settings):
        for key, value in dict(model=model, plugin="none", context=2048, predictor="direct", _depth=None, cache_mb=0, shared_mb=0, beginning="off", gpu_select=False, last_result=None).items():
            setattr(self, key, settings.get(key, value))
        self._lock = threading.Lock()
        self._start("exact", (folder, dict(os.environ), True))


class Local:
    """MetalPort's own local server on a free port."""

    def __init__(self, engine, reasoning="auto"):
        self.server = service.make_server(engine, 0, reasoning)
        self.thread = threading.Thread(target=self.server.serve_forever)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *_):
        self.server.shutdown()
        self.thread.join()
        self.server.server_close()

    def chat(self, count, messages=HELLO, stream=False):
        body = dict(messages=messages, max_tokens=count, stream=stream)
        q = urllib.request.Request(f"http://127.0.0.1:{self.server.server_port}/v1/chat/completions", json.dumps(body).encode(), {"Content-Type": "application/json"})
        raw = urllib.request.urlopen(q, timeout=60).read()
        if not stream:
            self.usage = json.loads(raw)["usage"]
            return json.loads(raw)["choices"][0]
        message, finish = {}, None
        for line in raw.decode().splitlines():
            if line.startswith("data: {"):
                choice = json.loads(line[6:])["choices"][0]
                finish = choice["finish_reason"] or finish
                for key, text in choice["delta"].items():
                    assert text                                                     # no empty deltas
                    message[key] = message.get(key, "") + text
        return dict(message=message, finish_reason=finish)


def parts(message):
    return message.get("reasoning_content") or "", message.get("content") or ""


@needs_libs
@needs_server
@pytest.mark.parametrize("name", ["muse", "muse-long", "muse-direct", "harmony", "qwen"])
def test_reasoning_and_answer_are_those_of_llama_cpp(folder, name):
    """Every cut of the answer, also inside a header and inside a character. Streamed and in one piece."""
    with LlamaServer(folder / f"{name}.gguf", "--jinja") as theirs, Native(folder, folder / f"{name}.gguf") as engine, Local(engine) as ours:
        for count in [*range(1, 17), 700]:
            want = theirs.post("/v1/chat/completions", messages=HELLO, max_tokens=count, temperature=0)["choices"][0]
            for stream in (False, True):
                got = ours.chat(count, stream=stream)
                assert parts(got["message"]) == parts(want["message"]), (count, stream)
                assert got["finish_reason"] == want["finish_reason"]


@needs_libs
def test_the_raw_text_stays_available(folder):
    with Native(folder, folder / "qwen.gguf") as engine:
        raw = engine.generate(HELLO, max_tokens=9)
        assert raw == "Hmé\n</think>\n\nYes sir"
        for reasoning, want in (("auto", ("Hmé", "Yes sir")), ("raw", ("", raw))):
            with Local(engine, reasoning) as ours:
                for stream in (False, True):
                    assert parts(ours.chat(9, stream=stream)["message"]) == want
    with Native(folder, folder / "muse.gguf") as engine:
        raw = engine.generate(HELLO, max_tokens=12)
        assert raw == " to=self<|message|>Aé.<|start|>assistant to=user<|message|>A"        # the tokenizer hides <|eom|>
        ids = engine.last_result["tokens"]
        for reasoning in ("auto", "split", "raw"):
            assert engine.generate(HELLO, max_tokens=12, reasoning=reasoning) == raw            # the raw text and tokens stay available
            assert engine.last_result["tokens"] == ids
            assert engine.last_result.get("message") == (None if reasoning == "raw" else dict(reasoning_content="Aé.", content="A"))
        with Local(engine, "raw") as ours:
            assert parts(ours.chat(12)["message"]) == parts(ours.chat(12, stream=True)["message"]) == ("", raw)


@needs_libs
def test_an_unknown_header_is_shown_and_not_lost(folder):
    with Native(folder, folder / "muse-odd.gguf") as engine, Local(engine) as ours:
        raw = engine.generate(HELLO, max_tokens=9)
        assert raw.startswith(" to=nobody") and raw.endswith("Yes")
        for stream in (False, True):
            got = ours.chat(9, stream=stream)
            assert parts(got["message"]) == ("", raw) and got["finish_reason"] == "stop"


@needs_libs
@needs_server
def test_an_answer_can_go_back_into_the_history(folder):
    """Clients append the whole message, so the reasoning field comes back and the template places it."""
    with LlamaServer(folder / "muse.gguf", "--jinja") as theirs, Native(folder, folder / "muse.gguf") as engine, Local(engine) as ours:
        message = ours.chat(16)["message"]
        assert set(message) == {"role", "content", "reasoning_content"}
        turns = HELLO + [message] + HELLO
        want = theirs.post("/v1/chat/completions", messages=turns, max_tokens=5, temperature=0)
        engine.generate(turns, max_tokens=5)
        assert len(engine.last_result["input_ids"]) == want["usage"]["prompt_tokens"]
        assert parts(ours.chat(5, turns)["message"]) == parts(want["choices"][0]["message"])


TEXTS = ["ab" * 9, "Tell me about harbours. " * 4, "ba " * 70, "x", "One two three, " * 30]


@needs_libs
@pytest.mark.parametrize("mode", ["direct", "lookup", "mtp"])
def test_different_chats_share_the_beginning(pairs, mode):
    """The template's own beginning is read once. A chat that restores it gets the tokens and every score of one that reads it."""
    stops = set()       # short messages stop a little earlier, all at the same place
    with Chats(pairs) as fresh, Chats(pairs) as keeps:
        for text in TEXTS + TEXTS[:2]:
            fresh.reset()
            want, first = fresh(text, mode=mode, shared_mb=8)
            got, stats = keeps(text, mode=mode, shared_mb=8)
            assert got == want and first["cache_n"] == 0
            assert got["tokens"] == fresh(text, mode=mode)[0]["tokens"]
            opening = stats["opening_n"]
            assert opening > 100 and stats["cache_n"] == (opening if opening in stops else 0)
            stops.add(opening)
            assert stats["cache_n"] + stats["fresh_n"] == stats["prompt_n"] and 0 < stats["shared_bytes"] <= 8 << 20
            if mode == "mtp":
                assert stats["accepted_n"] == first["accepted_n"] > 0
    assert len(stops) <= 2


@needs_libs
def test_a_beginning_beyond_the_window_is_for_fast_mode_only(pairs):
    with Chats(pairs, 32) as w:
        for text in TEXTS[:2]:
            plain, _ = w(text)
            got, stats = w(text, shared_mb=8)
            assert got == plain and stats["opening_n"] == stats["cache_n"] == stats["shared_bytes"] == 0
        plain = [w(text)[0]["tokens"] for text in TEXTS]
        for i, text in enumerate(TEXTS):
            got, stats = w(text, shared_mb=8, rounded=True)
            assert got["tokens"] == plain[i] and bool(stats["cache_n"]) == bool(i)


@needs_libs
def test_another_system_prompt_is_another_beginning(pairs):
    with Chats(pairs) as w:
        plain = {}
        for system, text, hit in (("Be kind.", "a", 0), ("Be kind.", "b", 1), ("Be kind!", "b", 0), (None, "b", 0), ("Be kind.", "c", 1), (None, "c", 1)):
            got, stats = w(text, system=system, shared_mb=8)
            assert bool(stats["cache_n"]) == bool(hit)
            plain[system, text] = got["tokens"]
        assert w("c", cache_mb=0, shared_mb=0)[1]["shared_bytes"] == 0         # a request without the option drops them
        for (system, text), tokens in plain.items():
            assert w(text, system=system)[0]["tokens"] == tokens


@needs_libs
def test_beginnings_and_whole_prompts_can_both_be_kept(pairs):
    with Chats(pairs) as w:
        both = dict(shared_mb=8, cache_mb=64)
        first = {}
        for text in TEXTS[:2]:
            w.reset()
            first[text] = w(text, **both)[0]
        w.reset()
        a, b, again = (w(text, **both) for text in (TEXTS[0], TEXTS[1], TEXTS[0]))
        assert [x[0] for x in (a, b, again)] == [first[TEXTS[0]], first[TEXTS[1]], first[TEXTS[0]]]
        assert (a[1]["cache_n"], b[1]["cache_n"], again[1]["cache_n"]) == (0, b[1]["opening_n"], again[1]["prompt_n"])


@needs_libs
@pytest.mark.parametrize("mode", ["direct", "lookup", "mtp"])
@pytest.mark.parametrize("rounded", [True, False])
def test_the_beginning_is_read_before_the_first_question(pairs, mode, rounded):
    """Every score is that of a chat that stops after the same beginning and reads it itself."""
    with Chats(pairs) as fresh, Chats(pairs) as ahead:
        ahead.read_ahead(mode, rounded)
        for text in TEXTS:
            fresh.reset()
            want, _ = fresh(text, mode=mode, rounded=rounded, shared_mb=8)
            got, stats = ahead(text, mode=mode, rounded=rounded)
            assert got == want
            assert stats["cache_n"] == stats["opening_n"] > 100 and stats["standard_bytes"] > 0 == stats["shared_bytes"]
            assert got["tokens"] == fresh(text, mode=mode, rounded=rounded)[0]["tokens"]
        if mode == "mtp":       # a request for one token drafts nothing
            assert ahead("one", count=1, mode=mode, rounded=rounded)[1]["cache_n"] > 100
        ahead.reset()           # holds nothing of a user, so it stays
        assert ahead("two" * 20, mode=mode, rounded=rounded)[1]["cache_n"] > 100
        assert ahead("two" * 20, mode=mode, rounded=rounded, system="Be kind.")[1]["cache_n"] == 0


@needs_libs
def test_a_question_that_comes_at_once_goes_first(pairs):
    with Chats(pairs) as w:
        line = json.dumps(dict(messages=HELLO, max_tokens=4, predictor="direct", rounded=True))
        w.p.stdin.write((json.dumps(dict(beginning=dict(rounded=True))) + "\n" + line + "\n").encode())
        w.p.stdin.flush()
        assert json.loads(w.p.stdout.readline()) == {"beginning": True}
        stats = json.loads(w.p.stdout.readline())["stats"]
        assert stats["cache_n"] == stats["opening_n"] == stats["standard_bytes"] == 0


@needs_libs
def test_the_beginning_follows_the_date(pairs):
    with Chats(pairs) as w:
        w.send(time_zone="A12")         # 12 hours behind UTC, then 14 before it: always another day
        w.read_ahead()
        today = w("hello", rounded=True)
        w.send(time_zone="B-14")
        time.sleep(0.5)
        tomorrow = w("hello", rounded=True)
        assert today[0]["ids"] != tomorrow[0]["ids"]
        assert today[1]["cache_n"] == tomorrow[1]["cache_n"] > 100


@needs_libs
@pytest.mark.parametrize("rounded", [True, False])
def test_a_beginning_of_yesterday_is_never_used(pairs, rounded):
    """The question comes right after midnight, before the worker has looked at the date again. Every score is that of an engine that knows only the new day."""
    with Chats(pairs) as w, Chats(pairs) as new:
        w.send(time_zone="A12")
        new.send(time_zone="B-14")
        assert w.send(beginning=dict(predictor="direct", rounded=rounded, rest_ms=0, every_ms=2000)) == {"beginning": True}
        time.sleep(0.5)
        old, stats = w("hello", rounded=rounded)
        assert stats["cache_n"] > 100
        w.send(time_zone="B-14")
        got, stats = w("hello", rounded=rounded)
        want, _ = new("hello", rounded=rounded)
        assert got == want and got["ids"] != old["ids"] and stats["cache_n"] == 0
        time.sleep(2.5)             # now it has looked, and read the new one
        got, stats = w("hello", rounded=rounded)
        new.reset()
        assert got == new("hello", rounded=rounded, shared_mb=8)[0] and got["ids"] == want["ids"] and stats["cache_n"] > 100


@needs_libs
def test_the_beginning_can_be_turned_off(pairs):
    with Chats(pairs) as w:
        w.read_ahead()
        assert w.send(beginning=None) == {"beginning": False}
        assert w("hello", rounded=True)[1]["standard_bytes"] == 0


@needs_libs
def test_a_stream_ends_with_the_usage_on_request(folder):
    with Native(folder, folder / "muse.gguf", beginning="on") as engine, Local(engine) as ours:
        time.sleep(1.2)
        body = dict(messages=[dict(role="user", content="one and more " * 9)], max_tokens=14, stream=True)
        for options, events in ((None, 0), ({"include_usage": False}, 0), ({"include_usage": True}, 1)):
            q = urllib.request.Request(f"http://127.0.0.1:{ours.server.server_port}/v1/chat/completions",
                                       json.dumps(dict(body, **({"stream_options": options} if options else {}))).encode(), {"Content-Type": "application/json"})
            lines = urllib.request.urlopen(q, timeout=60).read().decode().strip().split("\n\n")
            assert lines[-1] == "data: [DONE]"
            found = [x for x in (json.loads(line[6:]) for line in lines[:-1]) if "usage" in x]
            assert len(found) == events
            if events:
                assert found[0]["choices"] == [] and json.loads(lines[-2][6:]) == found[0]
                assert found[0]["usage"]["completion_tokens"] == 14 and found[0]["usage"]["prompt_tokens_details"]["cached_tokens"] > 100


@needs_libs
def test_the_server_reports_the_shared_part(folder):
    with Native(folder, folder / "muse.gguf", shared_mb=16) as engine, Local(engine) as ours:
        answers, cached = [], []
        for text in ("one", "two and more", "three"):
            text = text.ljust(40, ".")
            answers.append(parts(ours.chat(14, [dict(role="user", content=text)])["message"]))
            cached.append(ours.usage["prompt_tokens_details"]["cached_tokens"])
    assert answers == [("Aé.", "Aé")] * 3
    assert cached[0] == 0 and cached[1] == cached[2] > 100


@needs_libs
def test_exact_mode_leaves_no_small_batch_after_the_beginning(pairs):
    """On Metal a stop shortly before the end changes scores. The CPU cannot show that, so this checks the place of the stop."""
    ids = [(i*i + 7*i) % 100 + 3 for i in range(200)]
    with Chats(pairs) as w:
        for rest, rounded, stop in ((32, False, 168), (31, False, 137), (1, False, 167), (1, True, 199)):
            _, stats = w(None, ids=ids, opening=200 - rest, shared_mb=8, rounded=rounded)
            assert stats["opening_n"] == stop
        _, stats = w(None, ids=ids[:70], opening=60, shared_mb=8)           # nothing worth saving is left
        assert stats["opening_n"] == 0
        assert w("a", shared_mb=8)[1]["cache_n"] == 0 < w("b?", shared_mb=8)[1]["cache_n"]      # short questions share as well
