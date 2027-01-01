"""Chat answers in the worker and the local server against the pinned llama-server, on tiny made-up CPU models.

The models recite a script inside a real chat template, so an answer holds that model's own markup."""
import json
import os
from pathlib import Path
import subprocess
import sys
import threading
import time
import urllib.error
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
        for key, value in dict(model=model, plugin="none", context=2048, predictor="direct", _depth=None, cache_mb=0, shared_mb=0, beginning="off", chats_mb=0, read_ahead=0, chats_dir=None, chats_disk_mb=64, gpu_select=False, last_result=None).items():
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
@pytest.mark.parametrize("ahead", [0, 16])
def test_a_chat_over_midnight_keeps_nothing_after_the_old_date(pairs, ahead):
    with Chats(pairs) as w, Chats(pairs) as new:
        w.send(time_zone="A12")
        new.send(time_zone="B-14")
        talk = ["one and more " * 9, "Yes. " * 5, "two and more " * 9]
        request = dict(max_tokens=60, predictor="direct", stop_eos=False, rounded=True)
        messages = [dict(role="assistant" if i % 2 else "user", content=x) for i, x in enumerate(talk)]
        old = w.send(messages=messages[:1], chats_mb=64, read_ahead=ahead, **request)
        time.sleep(0.5)
        w.send(time_zone="B-14")
        got, want = w.send(messages=messages, chats_mb=64, read_ahead=ahead, **request), new.send(messages=messages, **request)
        same = next(i for i, (x, y) in enumerate(zip(old["input_ids"], got["input_ids"])) if x != y)
        assert got["input_ids"] == want["input_ids"] and got["tokens"] == want["tokens"] and got["stats"]["held_n"] <= same


@needs_libs
def test_the_beginning_can_be_turned_off(pairs):
    with Chats(pairs) as w:
        w.read_ahead()
        assert w.send(beginning=None) == {"beginning": False}
        assert w("hello", rounded=True)[1]["standard_bytes"] == 0


def ask(w, turns, mode="direct", count=60, **more):
    """One request of a conversation: user, answer, user, ... An answer may come with its reasoning."""
    messages = [dict(role="assistant" if i % 2 else "user", **(x if isinstance(x, dict) else dict(content=x))) for i, x in enumerate(turns)]
    r = w.send(messages=messages, max_tokens=count, predictor=mode, stop_eos=False, rounded=True, **more)
    return r["tokens"], r["stats"]


@needs_libs
@pytest.mark.parametrize("window", [2048, 32])
@pytest.mark.parametrize("mode", ["direct", "mtp"])
def test_the_next_question_reads_only_what_is_new(pairs, window, mode):
    """The answers are those of an engine that reads everything."""
    talk = ["Tell me about harbours. " * 9, "They are wet. " * 7, "And the boats? " * 5, "They swim. " * 20, "Why? " * 8]
    with Chats(pairs, window) as fresh, Chats(pairs, window) as w:
        before = 0
        for n in (1, 3, 5):
            want, first = ask(fresh, talk[:n], mode)
            got, stats = ask(w, talk[:n], mode, chats_mb=64)
            assert got == want and first["cache_n"] == 0
            assert stats["held_n"] == stats["cache_n"] == before and not stats["switched"] and stats["cache_n"] + stats["fresh_n"] == stats["prompt_n"]
            before = stats["prompt_n"]
            assert mode == "direct" or stats["accepted_n"] > 0
        # Another last question goes back to the end of the prompt before it, another chat takes only the template's text, and so does one after a request without the option.
        got, stats = ask(w, talk[:4] + ["How? " * 8], mode, chats_mb=64)
        assert got == ask(fresh, talk[:4] + ["How? " * 8], mode)[0] and 0 < stats["held_n"] < before
        got, stats = ask(w, ["No harbours " * 9], mode, chats_mb=64)
        assert got == ask(fresh, ["No harbours " * 9], mode)[0] and stats["held_n"] < ALIKE
        ask(w, talk[:1], mode)
        assert ask(w, talk[:3], mode, chats_mb=64)[1]["held_n"] == 0
        # One token is never drafted. The draft can join the chat later.
        ask(w, talk[:3], mode, 1, chats_mb=64)
        got, stats = ask(w, talk[:5], mode, chats_mb=64)
        assert got == ask(fresh, talk[:5], mode)[0] and stats["held_n"] > 0
        w.reset()
        assert ask(w, talk[:5], mode, chats_mb=64)[1]["held_n"] == 0


@needs_libs
@pytest.mark.parametrize("mode", ["direct", "mtp"])
def test_going_back_behind_a_long_answer(pairs, mode):
    """The answer pushes the prompt's last rows out of the window's cache. A copy of them was kept."""
    with Chats(pairs, 32) as fresh, Chats(pairs, 32) as w:
        question = "Tell me about harbours. " * 9
        ask(w, [question], mode, 2600, chats_mb=64)
        for talk in ([question, "Wet. " * 9, "And now? " * 5], [question, "Wet. " * 9, "And then? " * 5]):
            got, stats = ask(w, talk, mode, chats_mb=64)
            assert got == ask(fresh, talk, mode)[0] and stats["held_n"] > 100


ALIKE = 200          # all chats begin with the template's own text, about 190 tokens here
TALKS = [["Tell me about harbours. " * 9, "They are wet. " * 7, "And the boats? " * 5, "They swim. " * 20, "Why? " * 8],
         ["What is snow? " * 12, "It is cold. " * 9, "And hail? " * 9, "It is hard. " * 8, "And rain? " * 9]]


@needs_libs
@pytest.mark.parametrize("window", [2048, 32])
@pytest.mark.parametrize("mode", ["direct", "mtp"])
def test_chats_take_turns(pairs, window, mode):
    """A, B, A, B, A, B with a long last answer: each question reads only its own new part, as if the other chat did not exist."""
    with Chats(pairs, window) as fresh, Chats(pairs, window) as w:
        before = [0, 0]
        for n in (1, 3, 5):
            for i, talk in enumerate(TALKS):
                got, stats = ask(w, talk[:n], mode, 300, chats_mb=64)
                assert got == ask(fresh, talk[:n], mode, 300)[0]
                if n > 1:
                    assert stats["held_n"] == before[i] and stats["switched"]
                else:
                    assert stats["held_n"] < ALIKE
                assert mode == "direct" or stats["accepted_n"] > 0
                before[i] = stats["prompt_n"]
                time.sleep(0.2 if n == 3 else 0)        # copied in a pause, or when the other chat comes
        assert stats["chats_n"] == 2 and stats["chats_bytes"] > 0
        steps = {k: v for k, v in stats["copy_steps"].items() if k not in ("faults", "disk_reads")}
        assert {"model", "draft_rows", "memory", "state"} <= set(steps) and abs(sum(steps.values()) - stats["copy_ms"]) < 1     # a slow copy can be explained


@needs_libs
@pytest.mark.parametrize("window", [2048, 32])
@pytest.mark.parametrize("mode", ["direct", "mtp"])
def test_chats_with_the_same_system_prompt_read_it_once(pairs, window, mode):
    """A long common text that no chat ended with: cut off behind it if its rows are there, else the second chat leaves a mark for the third."""
    system = dict(role="system", content="Be a friendly helper for boats. " * 20)
    with Chats(pairs, window) as fresh, Chats(pairs, window) as w:
        kept = []
        for text in ("Tell me about harbours. " * 9, "What is snow? " * 12, "And rain? " * 9, "And rain? " * 9):
            request = dict(messages=[system, dict(role="user", content=text)], max_tokens=60, predictor=mode, stop_eos=False, rounded=True)
            want, got = fresh.send(**request), w.send(**request, chats_mb=64)
            assert got["tokens"] == want["tokens"]
            kept.append((got["stats"]["held_n"], got["stats"]["fork_n"], got["stats"]["prompt_n"]))
            time.sleep(0.1)
        assert kept[0][:2] == (0, 0)
        if window == 2048:
            assert all(held > 500 and not fork for held, fork, _ in kept[1:])
            assert kept[3][0] == kept[3][2] - 1     # the same question again
        else:
            assert kept[1][0] > 500 or kept[1][1] > 500
            assert all(held > 500 for held, _, _ in kept[2:])


@needs_libs
def test_the_oldest_chat_leaves_first_and_salts_share_nothing(pairs):
    with Chats(pairs) as w:
        # 3 MiB hold one chat of 2,300 tokens, not two.
        long = ["Third. " * 300, "Yes. " * 9, "And then? " * 9]
        for between, kept in (("Short. " * 9, True), ("Fourth. " * 300, False)):
            w.reset()
            for text in (long[0], between):
                ask(w, [text], chats_mb=3)
                time.sleep(0.2)
            stats = ask(w, long, chats_mb=3)[1]
            assert (stats["held_n"] > 2000) == kept and stats["chats_bytes"] < 3 * 2**20
        w.reset()
        ask(w, TALKS[0][:1], chats_mb=64, cache_salt="a")
        for salt in ("b", ""):
            assert ask(w, TALKS[0][:3], chats_mb=64, cache_salt=salt)[1]["held_n"] == 0
        assert ask(w, TALKS[0][:3], chats_mb=64, cache_salt="a")[1]["held_n"] > 0
        w.reset()
        # Nothing stays when the option is off.
        ask(w, TALKS[0][:1], chats_mb=64)
        ask(w, TALKS[1][:1])
        assert ask(w, TALKS[0][:3], chats_mb=64)[1]["held_n"] == 0


@needs_libs
@pytest.mark.parametrize("window", [2048, 32])
@pytest.mark.parametrize("mode", ["direct", "mtp"])
def test_an_answer_is_read_before_the_next_question(pairs, window, mode):
    """Without its reasoning it is another text than the one that was written. Then only the question is new."""
    with Chats(pairs, window) as fresh, Chats(pairs, window) as w:
        talks, new = [[], []], {}
        for turn in range(3):
            for i, talk in enumerate(talks):
                talk.append(dict(role="user", content=f"Question {turn} of chat {i}. " * 9))
                request = dict(messages=talk, max_tokens=90, predictor=mode, stop_eos=False, rounded=True, reasoning="auto")
                want, got = fresh.send(**request), w.send(**request, chats_mb=64, read_ahead=64)
                assert got["tokens"] == want["tokens"]
                new[turn, i] = got["stats"]["fresh_n"]
                talk.append(dict(role="assistant", content=(got.get("message") or {}).get("content") or got["text"]))
                time.sleep(0.4)
                assert turn == 0 or got["stats"]["ahead_n"] >= 0
        question = len(w.send(messages=[dict(role="user", content=talks[0][0]["content"])], max_tokens=1, predictor="direct", rounded=True)["input_ids"])
        assert all(new[turn, i] < question for turn in (1, 2) for i in (0, 1)), (new, question)


@needs_libs
def test_saved_chats_go_when_memory_is_short(pairs):
    with Chats(pairs) as w:
        for short in (1, 2):
            w.reset()
            w.send(pressure=1)
            for talk in TALKS:
                ask(w, talk[:1], chats_mb=-1)
                time.sleep(0.2)
            w.send(pressure=short)
            stats = ask(w, TALKS[0][:3], chats_mb=-1)[1]
            assert stats["switched"] == (short == 1) and 0 < stats["chats_room"] <= 768 * 2**20
            assert stats["chats_bytes"] == 0 or short == 1


@needs_libs
@pytest.mark.parametrize("look_ms, left", [(0, 0), (10**9, 2)])
def test_saved_chats_also_go_while_an_answer_is_written(pairs, look_ms, left):
    """Memory gets short within a request. The chat that answers stays, also if its copy was just brought back."""
    with Chats(pairs) as fresh, Chats(pairs) as w:
        for talk in TALKS:
            ask(w, talk[:1], chats_mb=64)
            time.sleep(0.2)
        w.send(pressure=2, look_ms=look_ms)
        got, stats = ask(w, TALKS[0][:3], chats_mb=64)
        assert stats["switched"] and stats["chats_n"] == left and got == ask(fresh, TALKS[0][:3])[0]


@needs_libs
@pytest.mark.parametrize("window", [2048, 32])
@pytest.mark.parametrize("mode", ["direct", "mtp"])
def test_chats_in_files_outlive_the_engine(pairs, tmp_path, window, mode):
    folder = tmp_path / "chats"
    talks = [[talk[0] * 3, *talk[1:]] for talk in TALKS]       # a file has to save at least 256 tokens
    def start(w, build="a"):
        found = w.send(chats_folder=str(folder), most_mb=64, rest_ms=50, build=build)
        return found["chats_folder"], found["usable"]
    with Chats(pairs, window) as w:
        assert start(w) == (0, 0)
        for talk in talks:
            ask(w, talk[:1], mode, chats_mb=64)
            time.sleep(0.3)
        assert ask(w, talks[0][:3], mode, chats_mb=64)[1]["files_n"] == 2
    # The last answer was copied when it was sent, and written at the end. It replaced the older file of the same chat.
    assert len(list(folder.glob("*.mpchat"))) == len(list(folder.iterdir())) == 2
    assert folder.stat().st_mode & 0o777 == 0o700 and all(f.stat().st_mode & 0o777 == 0o600 for f in folder.iterdir())
    with Chats(pairs, window) as fresh, Chats(pairs, window) as w:
        assert start(w, "b") == (2, 0)          # another build: refused, not loaded
        assert not ask(w, talks[0][:3], mode, chats_mb=64)[1]["from_file"]
        w.send(reset=True, keep_files=True)
        assert start(w) == (2, 2)
        for talk, n in ((talks[0], 5), (talks[1], 3)):
            got, stats = ask(w, talk[:n], mode, chats_mb=64)
            assert got == ask(fresh, talk[:n], mode)[0] and stats["held_n"] > 450 and stats["from_file"] and stats["switched"]
            assert mode == "direct" or stats["accepted_n"] > 0
        assert ask(w, ["Else. " * 9], mode, chats_mb=64, cache_salt="x")[1]["held_n"] == 0
    with Chats(pairs, window) as w:
        name = max(folder.iterdir(), key=lambda f: f.stat().st_size)
        name.write_bytes(name.read_bytes()[:-9])                # damaged: read in full instead
        start(w)
        for talk in talks:
            assert "tokens" in w.send(messages=[dict(role="user", content=talk[0])], max_tokens=4, predictor=mode, rounded=True, chats_mb=64)
        w.reset()
        assert not list(folder.iterdir())
    with Chats(pairs, window) as w:
        start(w)
        ask(w, talks[0][:1], mode, chats_mb=64)
        (folder / "x.mpchat.part").write_bytes(b"half a file")
    # Another model does not read them either, also if its file has the same name, size and date.
    for name in ("target.gguf", "draft.gguf"):
        a, b = (pairs / f"{n}/{name}" for n in (2048, 32))
        assert a.stat().st_size == b.stat().st_size
        os.utime(a, (1, 1))
        os.utime(b, (1, 1))
    with Chats(pairs, window) as w:
        start(w)
        ask(w, talks[1][:1], mode, chats_mb=64)
    with Chats(pairs, window) as w:
        assert start(w)[0] == 2
    with Chats(pairs, 32 if window == 2048 else 2048) as w:
        assert start(w) == (2, 0) and not (folder / "x.mpchat.part").exists()


@needs_libs
def test_files_of_other_programs_stay_in_a_folder_for_chats(pairs, tmp_path):
    """Say, the user's downloads. Only the engine's own unfinished files go."""
    theirs = [tmp_path / name for name in ("film.part", "film.mp4.part", ".part", "mpchat.part")]
    for f in theirs:
        f.write_bytes(b"half a download")
    (tmp_path / "mine.mpchat.part").write_bytes(b"half a chat")
    with Chats(pairs) as w:
        w.send(chats_folder=str(tmp_path), most_mb=64, rest_ms=20)
        assert all(f.exists() for f in theirs) and not (tmp_path / "mine.mpchat.part").exists()
        (tmp_path / "x.mpchat.part").mkdir()                # cannot be deleted like a file: no reason to fail
        (tmp_path / "x.mpchat.part" / "full").write_bytes(b"")
        assert w.send(chats_folder=str(tmp_path), most_mb=64, rest_ms=20)["chats_folder"] == 0
        ask(w, [TALKS[0][0] * 3], chats_mb=64)
        time.sleep(0.4)
        assert len(list(tmp_path.glob("*.mpchat"))) == 1
        w.reset()                                           # deletes the chats
        assert not list(tmp_path.glob("*.mpchat"))
    assert all(f.read_bytes() == b"half a download" for f in theirs) and (tmp_path / "x.mpchat.part" / "full").exists()


@needs_libs
def test_only_a_new_folder_for_chats_gets_rights(pairs, tmp_path):
    """A folder that was there may be shared. What the engine creates is only for the user, and so is every file."""
    old, new = tmp_path / "old", tmp_path / "a" / "b"
    old.mkdir()
    old.chmod(0o755)
    with Chats(pairs) as w:
        for folder, rights in ((old, 0o755), (new, 0o700)):
            w.send(chats_folder=str(folder), most_mb=64, rest_ms=20)
            ask(w, [TALKS[0][0] * 3], chats_mb=64)
            time.sleep(0.4)
            files = list(folder.iterdir())
            assert folder.stat().st_mode & 0o777 == rights and files and all(f.stat().st_mode & 0o777 == 0o600 for f in files)
            w.reset()


@needs_libs
def test_a_folder_for_chats_stays_within_its_limit(pairs, tmp_path):
    with Chats(pairs) as w:
        w.send(chats_folder=str(tmp_path), most_mb=3, rest_ms=20)
        for word in ("Third. ", "Fourth. ", "Fifth. "):
            ask(w, [word * 300], chats_mb=64)
            time.sleep(0.4)
        assert sum(f.stat().st_size for f in tmp_path.iterdir()) <= 3 * 2**20 and len(list(tmp_path.iterdir())) == 1
    (tmp_path / "old.mpchat").write_bytes(bytes(2 * 2**20))       # of another program version, and the oldest
    os.utime(tmp_path / "old.mpchat", (1, 1))
    with Chats(pairs) as w:
        assert w.send(chats_folder=str(tmp_path), most_mb=3, rest_ms=20)["chats_folder"] == 1
        assert not (tmp_path / "old.mpchat").exists()


@needs_libs
def test_a_new_day_does_not_cost_the_chat(folder):
    """Reading the new beginning clears the memory. The chat was copied before."""
    with Chats(folder) as w:
        talk = ["one and more " * 9, "Yes. " * 5, "two and more " * 9]
        ask(w, talk[:1], chats_mb=64)
        w.read_ahead()
        _, stats = ask(w, talk, chats_mb=64)
        assert stats["held_n"] > 0 and stats["switched"]


@needs_libs
def test_the_server_keeps_chats_and_forgets_them_on_request(folder):
    with Native(folder, folder / "muse.gguf", chats_mb=16) as engine, Local(engine) as ours:
        engine.mode = "fast"
        talk = [dict(role="user", content="one and more " * 9), dict(role="assistant", content="Aé"), dict(role="user", content="two and more")]
        kept = []
        for n in (1, 3, 1, 3):
            if len(kept) == 2:
                q = urllib.request.Request(f"http://127.0.0.1:{ours.server.server_port}/v1/chats", method="DELETE")
                assert json.loads(urllib.request.urlopen(q, timeout=60).read())["deleted"]
            ours.chat(14, talk[:n])
            kept.append(ours.usage["prompt_tokens_details"]["cached_tokens"])
        assert kept[0] == kept[2] == 0 and kept[1] == kept[3] > 100
        # A page in a browser cannot do that: neither the question whether it may nor the request itself is accepted.
        address = f"http://127.0.0.1:{ours.server.server_port}/v1/chats"
        for method in ("OPTIONS", "DELETE"):
            with pytest.raises(urllib.error.HTTPError) as refused:
                urllib.request.urlopen(urllib.request.Request(address, method=method, headers={"Origin": "http://example.com"}), timeout=60)
            assert refused.value.code in (403, 501) and not any(k.lower().startswith("access-control") for k in refused.value.headers)
        ours.chat(14, talk)
        assert ours.usage["prompt_tokens_details"]["cached_tokens"] > 100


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


def test_a_copy_of_a_hybrid_chat_keeps_only_its_newest_mark(tmp_path):
    """Each mark of Qwen4 holds 80 MB. The one of a beginning that other chats share stays."""
    text = (ROOT / "metalport/gguf/chat_memory.h").read_text()
    body = text[text.index("    void last_mark_only() {"):]
    body = body[:body.index("\n    }\n") + 7]
    (tmp_path / "a.cpp").write_text("#include <cstdio>\n#include <vector>\nstruct M { int pos; bool fork; };\nstruct C { std::vector<M> marks;\n" + body + """};
int main() {
    for (C c : {C{{}}, C{{{9,false}}}, C{{{5,false},{9,false}}}, C{{{2,true},{5,false},{9,false}}}, C{{{5,false},{7,true},{9,false}}}, C{{{5,false},{9,false},{11,true}}}}) {
        c.last_mark_only();
        for (auto & m : c.marks) std::printf("%d%s ",m.pos,m.fork ? "f" : "");
        std::puts("");
    }
}""")
    subprocess.run(["clang++", "-std=c++17", "-Wall", "-Werror", "-fsanitize=address,undefined", tmp_path / "a.cpp", "-o", tmp_path / "a"], check=True)
    assert [x.strip() for x in subprocess.check_output([tmp_path / "a"], text=True).splitlines()] == ["", "9", "9", "2f 9", "7f 9", "9 11f"]
    assert "if (llama_model_is_hybrid(model) || llama_model_is_recurrent(model)) chat.last_mark_only();" in text


def test_memory_of_dropped_copies_goes_back_to_the_system(tmp_path):
    """macOS goes on counting large blocks that malloc got back. And a small chat in the block of a large one takes only what it needs."""
    text = (ROOT / "metalport/gguf/chat_memory.h").read_text()
    body = text[text.index("struct Bytes {"):text.index("struct ChatMemory {")]
    (tmp_path / "a.cpp").write_text("".join(f"#include <{x}>\n" for x in ("cstdio", "cstdlib", "cstring", "list", "memory", "new", "libproc.h", "sys/mman.h", "unistd.h")) + body + """
size_t used() { rusage_info_v4 r{}; proc_pid_rusage(getpid(),RUSAGE_INFO_V4,(rusage_info_t *)&r); return r.ri_phys_footprint; }
constexpr size_t MB = 1 << 20;
int main() {
    const size_t start = used();
    bool good = true;
    std::list<Bytes> list;
    const auto right = [&](const char * what) {        // what the blocks say they take is what macOS counts
        size_t held = 0;
        for (auto & b : list) held += b.capacity();
        const size_t now = used()-start;
        if (now > held+8*MB || held > now+8*MB) { good = false; std::printf("%s: %zu MB held, %zu MB counted. ",what,held/MB,now/MB); }
    };
    const auto fill = [&](Bytes & b, size_t n, int x) { b.resize(n); std::memset(b.data(),x,n); };
    for (size_t i = 0; i < 9; ++i) {
        if (list.size() > 2) list.pop_back();
        Bytes b;
        fill(b,(60+i*9)*MB,1);
        list.push_front(std::move(b));
        right("copies come and go");
    }
    Bytes & b = list.front();
    const auto * same = b.data();
    const size_t large = b.size();
    for (size_t n : {large/2+1, 7*MB+5, size_t(1), 30*MB, large+large/9}) {
        fill(b,n,2);
        good = good && b.data() == same && b.size() == n && b.capacity() == Bytes::pages(n);
        right("another size");
    }
    fill(b,2*large,3);                                  // too large for the block
    right("a new block");
    same = b.data();
    Bytes other = b;
    fill(other,large,4);                                // somebody else reads it: new memory
    good = good && other.data() != same && b.data() == same && b.size() == 2*large && b[2*large-1] == 3;
    b.resize(0);
    good = good && b.empty() && !b.capacity() && !b.data();
    other = Bytes{};
    list.clear();
    right("all gone");
    std::puts(good ? "good" : "");
}""")
    subprocess.run(["clang++", "-std=c++17", "-Wall", "-Werror", tmp_path / "a.cpp", "-o", tmp_path / "a"], check=True)
    assert subprocess.check_output([tmp_path / "a"], text=True).strip() == "good"


@needs_libs
@pytest.mark.parametrize("window", [2048, 32])
@pytest.mark.parametrize("mode", ["direct", "mtp"])
def test_kept_chats_stay_within_their_limit(pairs, window, mode):
    """Large and small chats in turns, with a store that is nearly full. Copies and the marks of the running chat count together."""
    with Chats(pairs, window) as w:
        size = 3 if window == 2048 else 1           # a short window makes small copies
        most, full, left = size * 2**20, 0, False
        for i, words in enumerate((300, 9, 150, 300, 20, 200, 9, 9, 300, 40)):
            stats = ask(w, [f"{i}. " + "Third. " * words], mode, chats_mb=size)[1]
            total = stats["chats_bytes"] + stats["chat_bytes"]
            assert total <= most, (i, stats["chats_bytes"], stats["chat_bytes"])
            full, left = max(full, total), left or stats["chats_n"] < i
            time.sleep(0.2)
        assert left and full > most / 2, (left, full)
