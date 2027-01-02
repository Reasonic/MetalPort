"""The worker around our own engine, with llama.cpp on the processor as the engine behind it. Today's worker is the reference for every token."""
import array
import http.client
import json
import os
import random
import subprocess
import sys
import threading
import time

import pytest

from test_gguf_chat import HELLO, Chats, Local, Native, chain, folder, pairs     # noqa: F401, two are fixtures
from test_gguf_dflash2 import LIBS, PIN, ROOT, needs_libs

pytestmark = needs_libs
REST = dict(chats_mb=64, rounded=True, predictor="mtp", stop_eos=False)
LONG = [(i*i + 7*i) % 100 + 3 for i in range(3000)]
PROMPTS = {1: LONG[:700], 2: LONG[37:127], 3: LONG[53:2053], 4: LONG[:700][::-1]}      # LONG repeats after 100 tokens: none may begin like another


@pytest.fixture(scope="module")
def own(tmp_path_factory, pairs):       # noqa: F811
    """A folder like today's worker's, with the new worker in it. MP_TEST_WORKER: a finished program to test instead, in whatever language. It has the
    stand-in engine (engine_c.h) in it, and these tests know it only by its lines."""
    out = tmp_path_factory.mktemp("own")
    if "MP_TEST_WORKER" in os.environ:
        os.symlink(os.environ["MP_TEST_WORKER"], out / "metalport-engine")
        return out
    core = ROOT / "metalport/gguf/core"
    include = [f"-I{PIN / d}" for d in ("include", "common", "vendor", "vendor/sheredom", "ggml/include")]
    subprocess.run(["clang++", "-O1", "-std=c++17", "-Wall", "-Wno-deprecated-declarations", *include, f"-I{core}", core / "worker.cpp", ROOT / "validation/gguf/core/machine_llama.cpp", f"-L{LIBS}",
                    "-lllama-common", "-lllama", "-lggml", "-lggml-base", "-lggml-cpu", f"-Wl,-rpath,{LIBS}", "-o", out / "metalport-engine"], check=True)
    return out


class Fast(Native):
    """The Python engine in fast mode, the only one of our own engine."""

    def _start(self, mode, prepared):
        prepared[1].update({k: v for k, v in os.environ.items() if k.startswith("MP_TEST_")})       # which it gives to no worker
        self._prepared, self._allow_untested = prepared, False
        super()._start("fast", prepared)

    def _prepare(self, mode, allow_untested=False):
        return self._prepared


class Side:
    """Requests side by side. Each has a number, and every line of the worker names its request."""

    def __init__(self, own, pairs, window=2048, model=None, **env):     # noqa: F811
        self.p = subprocess.Popen([own / "metalport-engine", model or pairs / f"{window}/target.gguf", "4096", "15", "dflash2"], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                                  env={**os.environ, **{k: str(v) for k, v in env.items()}})
        self.info = json.loads(self.p.stdout.readline())
        assert self.info.get("protocol") == 2 and self.info["engine"] == "own", self.info

    def put(self, **line):
        self.p.stdin.write(json.dumps(line).encode() + b"\n")
        self.p.stdin.flush()

    def start(self, number, ids, count, **more):
        self.put(id=number, ids=ids, max_tokens=count, stream=True, **{**REST, **more})

    def line(self):
        event = json.loads(self.p.stdout.readline())
        assert "error" not in event, event
        return event

    def reset(self):
        self.put(reset=True)
        assert self.line() == {"reset": True}

    def read(self, until):
        results, order = {}, []
        while not until(results, order):
            event = self.line()
            if "bytes" in event:
                order.append(event["request"])
            else:
                results[event["request"]] = event
        return results, order

    def whole(self, request):
        self.put(id=98, **request)
        return self.read(lambda r, _: 98 in r)[0][98]

    def ask(self, ids, count, number=99, **more):
        self.start(number, ids, count, **more)
        return self.read(lambda r, _: number in r)[0][number]

    def __enter__(self):
        return self

    def __exit__(self, kind, *_):
        self.p.stdin.close()
        code = self.p.wait(20)
        assert kind or code == 0


@pytest.fixture(scope="module")
def today(pairs):       # noqa: F811
    """Answers of today's worker, each to an empty memory."""
    known, workers = {}, {}

    def answer(window, ids, count):
        key = window, tuple(ids), count
        if key not in known:
            if window not in workers:
                workers[window] = Chats(pairs, window)
            workers[window].reset()
            known[key] = workers[window].send(ids=ids, max_tokens=count, **REST)["tokens"]
        return known[key]
    yield answer
    for w in workers.values():
        w.__exit__()


@pytest.mark.parametrize("fixed", [0, 11])
@pytest.mark.parametrize("together, room", [(4, 400), (4, 44), (4, 30), (1, 400), (1, 44)])
def test_a_long_question_is_not_passed_over_for_ever(own, pairs, today, together, room, fixed):     # noqa: F811
    """Five others are always there, and a new one comes for each that has ended: short and middle questions, short and longer answers. With much memory, and with so little that not all fit.
    The long one may take 1.5 times what a fair share would give it: that is its time alone, divided at each moment by the number of requests that are there.
    fixed: small pieces cost far more for each token, as with the real engine. That is what made it wait 73 s there instead of 31."""
    chance, ids = random.Random(7), LONG[53:1953]
    with Side(own, pairs, MP_TEST_TOGETHER=together, MP_TEST_AHEAD=2, MP_TEST_PLACES=8, MP_TEST_PIECE=2048, MP_TEST_FIXED=fixed, MP_TURN_MS=20) as w:
        w.reset()
        alone = w.ask(ids, 30, chats_mb=room)["stats"]["wall_ms"]/1e3
        w.reset()
        live, got, number, others, share, fair = {}, [], 1, 0, 0, None
        began = ticked = time.monotonic()
        while True:
            while len(live) < 5:
                number += 1
                live[number] = at, count, length = chance.randrange(100), chance.choice((1, 20, 60)), chance.choice((40, 90, 200, 400, 700))
                w.start(number, LONG[at:at + length], count, chats_mb=room)
            if number == 6:
                w.start(1, ids, 30, chats_mb=room)
                number += 1
            event, now = w.line(), time.monotonic()
            share, ticked = share + (now - ticked)/(len(live) + 1), now
            if fair is None and share >= alone: fair = now - began
            assert fair is None or now - began < 1.5*fair, (f"{now - began:.2f} s, fair {fair:.2f} s, alone {alone:.2f} s, {others} others have ended")
            if "stats" not in event: continue
            if event["request"] == 1:
                got.append((ids, 30, event["tokens"]))
                break
            at, count, length = live.pop(event["request"])
            got.append((LONG[at:at + length], count, event["tokens"]))
            others += 1
        print(f"together {together}, {room} MB: {now - began:.2f} s, fair {fair or 0:.2f} s, alone {alone:.2f} s, {others} others have ended, rests {event['stats']['rests']}, again {event['stats']['again_n']}")
        for n in live: w.put(cancel=n)
        w.read(lambda r, _: len(r) == len(live))
    for text, count, tokens in got: assert tokens == today(2048, text, count)


AHEAD = dict(MP_TEST_AHEAD=2, MP_TEST_PLACES=8, MP_TEST_PIECE=2048, MP_TEST_FIXED=33, MP_TEST_ROUND=4, MP_TURN_MS=60)        # times as with the real engine, about eight times as fast


def texts_of(w, number, until, others):
    """The lines of one request as they come, each with its time, up to its result or until() is true. others: results of the other ones."""
    got = []
    while True:
        event = w.line()
        if event.get("request") != number:
            if "stats" in event: others[event["request"]] = event
            continue
        got.append((time.monotonic(), event))
        if "stats" in event or until(got): return got


@pytest.mark.parametrize("on", [1, 0])
@pytest.mark.parametrize("together", [1, 4])
def test_an_answer_goes_on_evenly_while_a_long_question_is_read(own, pairs, today, together, on):       # noqa: F811
    """The worker writes some rounds ahead and hands their text out while a large piece is read. No text waits for more than 2 s, which are four slices, and with a real engine's times no
    pause is longer than half a second, one slice. Alone no text waits. MP_HAND_OUT=0: never."""
    with Side(own, pairs, MP_TEST_TOGETHER=together, MP_HAND_OUT=on, **AHEAD) as w:
        w.reset()
        alone = w.ask(LONG[:90], 400)
        assert alone["stats"]["aside_ms"] == 0
        w.ask(LONG[11:1911], 1)                         # it knows now what large pieces cost
        w.reset()
        w.start(1, LONG[:90], 400)
        rest = {}
        got = texts_of(w, 1, lambda g: len(g) == 9, rest)
        w.start(2, LONG[53:1953], 1)
        w.put(id=3, ids=LONG[37:1937], max_tokens=1, **REST)
        got += texts_of(w, 1, lambda g: False, rest)
        while len(rest) < 2:
            if "stats" in (event := w.line()): rest[event["request"]] = event
        said, stats = got[-1][1], got[-1][1]["stats"]
        gaps = sorted(b[0] - a[0] for a, b in zip(got, got[1:]))
        print(f"together {together}, on {on}: aside {stats['aside_ms']:.0f} ms, pauses {[round(1e3*g) for g in gaps[-4:]]} ms, long ones {[round(r['stats']['wall_ms']) for r in rest.values()]} ms")
        assert said["tokens"] == alone["tokens"] == [e["id"] for _, e in got[:-1]] == today(2048, LONG[:90], 400)
        assert b"".join(bytes(e["bytes"]) for _, e in got[:-1]).decode("utf-8", "replace") == said["text"] == alone["text"]
        assert rest[2]["tokens"] == today(2048, LONG[53:1953], 1) and rest[3]["tokens"] == today(2048, LONG[37:1937], 1)
        assert 60 < stats["aside_ms"] <= 4*60 + 10 if on else stats["aside_ms"] == 0
        assert not on or gaps[-1] <= 0.06


@pytest.mark.parametrize("state", [0])
@pytest.mark.parametrize("together", [1, 4])
def test_who_stops_while_text_waits_goes_on_from_what_was_sent(own, pairs, today, together, state):       # noqa: F811
    """What waited is gone: no line of it comes, the result ends with what was sent, and the chat goes on from there, at once and beside the one that is still read."""
    chance, unsent = random.Random(5), 0
    with Side(own, pairs, MP_TEST_TOGETHER=together, MP_TEST_STATE=state, **AHEAD) as w:
        for turn in range(16):
            w.reset()
            w.start(1, LONG[:90], 400)
            results = {}
            got = texts_of(w, 1, lambda g: len(g) == 9, results)
            w.start(2, LONG[53:1953], 5)
            until = time.monotonic() + chance.uniform(0.02, 0.45)
            got += texts_of(w, 1, lambda g: time.monotonic() > until or (turn % 4 > 1 and g[-1][0] - g[max(0, len(g) - 2)][0] > 0.02), results)        # half of them behind a text that waited
            if "stats" in got[-1][1]:
                if 2 not in results: w.read(lambda r, _: 2 in r)
                continue
            w.put(cancel=1)
            left = time.monotonic()
            got += texts_of(w, 1, lambda g: False, results)
            ids, said = [e["id"] for _, e in got[:-1]], got[-1][1]
            assert said["finish_reason"] == "cancelled" and got[-1][0] - left < 0.06
            assert said["tokens"] == ids and said["text"] == b"".join(bytes(e["bytes"]) for _, e in got[:-1]).decode("utf-8", "replace")
            unsent += said["stats"]["unsent_n"] > 0
            more = LONG[:90] + ids + LONG[200 + turn:230 + turn]
            if turn % 2: w.start(3, more, 30)
            want = {2, 3} if turn % 2 else {2}
            if not want <= {*results}: results.update(w.read(lambda r, _: want <= {*r, *results})[0])
            if turn % 2 == 0: results[3] = w.ask(more, 30)
            assert results[2]["tokens"] == today(2048, LONG[53:1953], 5)
            assert results[3]["tokens"] == today(2048, more, 30)
            assert results[3]["stats"]["held_n"] >= 89
        assert unsent >= 4, unsent


@pytest.mark.parametrize("name", ["talks", "muse-long"])
def test_an_answer_may_end_while_its_text_waits(own, folder, talks, name):        # noqa: F811
    """At its limit, by a stop text, or when it goes from its reasoning to the answer. Everything comes, once and in order."""
    chance, waited = random.Random(6), 0
    with Side(own, None, model=folder / f"{name}.gguf", **AHEAD) as w:
        long = dict(messages=[dict(role="user", content="hi there " * 400)], max_tokens=3, reasoning="auto", **REST)
        for turn in range(24):
            asked = dict(messages=HELLO, max_tokens=chance.randrange(100, 400), reasoning=("auto", "raw")[turn % 2], stream=True, **REST)
            whole = w.whole(dict(asked, stream=False))
            text = whole["message"]["content"] if "message" in whole else whole["text"]
            if turn % 3 == 0 and len(text) > 30 and "\ufffd" not in (stop := text[-9:-4]):
                asked["stop_texts"] = [stop]
                whole = w.whole(dict(asked, stream=False))
            w.put(id=1, **asked)
            rest = {}
            got = texts_of(w, 1, lambda g: len(g) == 4, rest)
            long["messages"][0]["content"] = f"{turn} " + "hi there " * 400
            w.put(id=2, **long)
            got += texts_of(w, 1, lambda g: False, rest)
            if 2 not in rest: w.read(lambda r, _: 2 in r)
            said = got[-1][1]
            waited += said["stats"]["aside_ms"] > 0
            same = ("message", "finish_reason") if "stop_texts" in asked and "message" in whole else ("text", "tokens", "message", "finish_reason")       # behind a stop text a few tokens more or less are read, as always
            assert [said.get(k) for k in same] == [whole.get(k) for k in same]
            for kind in ("reasoning_content", "content"):
                if "message" in said: assert "".join(e.get("parts", {}).get(kind, "") for _, e in got[:-1]) == said["message"][kind]
            if "message" not in said: assert b"".join(bytes(e["bytes"]) for _, e in got[:-1]).decode("utf-8", "replace") == said["text"]
        assert waited >= 8, waited


@pytest.mark.parametrize("every", [0, 50])
def test_the_worker_says_that_it_is_at_work(own, pairs, today, every):       # noqa: F811
    """Long questions that are read for a while, when nobody writes: a short line comes again and again, so the server can tell work from a fault. None while nothing is open, and none unless the server asks for it."""
    with Side(own, pairs, MP_TEST_TOGETHER=4, **({"MP_ALIVE_MS": every} if every else {}), **{**AHEAD, "MP_TEST_FIXED": 400}) as w:
        w.reset()
        time.sleep(0.3)
        for n in (1, 2): w.start(n, LONG[n:n + 1900], 1)
        last, gaps, alive, ends = time.monotonic(), [], [], {}
        while len(ends) < 2:
            event = w.line()
            gaps.append(time.monotonic() - last)
            last += gaps[-1]
            if "alive" in event:
                assert [*event] == ["alive"]
                alive.append(event["alive"])
            if "stats" in event: ends[event["request"]] = event["tokens"]
        assert all(ends[n] == today(2048, LONG[n:n + 1900], 1) for n in ends)
        assert w.info["alive"] == bool(every)
        # it grows when a piece has ended, not because time passes
        assert len(alive) >= 5 and max(gaps) < 0.1 and alive == sorted(alive) and 1 < len({*alive}) < len(alive) if every else not alive and max(gaps) > 0.3
        w.reset()


@pytest.mark.parametrize("others", [False, True])
def test_a_piece_that_the_engine_gives_up_is_read_again(own, pairs, today, others):       # noqa: F811
    """The engine may give a piece up although nobody asked, as when the Neural Engine fails, and wants smaller ones from then on. Nothing is lost or read twice, and the next long question is right as well."""
    with Side(own, pairs, MP_TEST_TOGETHER=4, MP_TEST_PLACES=8, MP_TEST_PIECE=2048, MP_TEST_FAIL=1, MP_NOTE_STEPS=1) as w:
        w.reset()
        asked = {1: (LONG[1:1501], 20), 2: (LONG[2:1802], 20)}
        if others: asked[3] = (LONG[3:90], 200)
        for n in [*asked][2:] + [1]: w.start(n, *asked[n], how=True)
        ends = {}
        while 1 not in ends:
            e = w.line()
            if "stats" in e: ends[e["request"]] = e
        w.start(2, *asked[2], how=True)
        while len(ends) < len(asked):
            e = w.line()
            if "stats" in e: ends[e["request"]] = e
        for n, e in ends.items(): assert e["tokens"] == today(2048, *asked[n])
        assert ends[1]["stats"]["breaks"] == 1 and ends[2]["stats"]["breaks"] == 0
        steps = ends[1]["how"]
        assert sum(len(ids) for at, ids in steps if at < 1500) == 1500 and max(len(ids) for _, ids in steps) <= 200
        w.reset()


@pytest.mark.parametrize("together", [1, 4])
def test_a_text_can_be_read_again_in_the_same_steps(own, pairs, today, together):       # noqa: F811
    """With MP_NOTE_STEPS the worker says how each text was read, also what it took from another chat, and reads a question again in exactly these steps. The stop test needs that:
    the real engine rounds differently if a prompt is cut elsewhere."""
    with Side(own, pairs, MP_TEST_TOGETHER=together, MP_TEST_AHEAD=2, MP_TEST_PLACES=8, MP_TURN_MS=2, MP_NOTE_STEPS=1) as w:
        w.reset()
        said = w.ask(LONG[:900], 40)["tokens"]
        texts = {1: LONG[:900] + said + LONG[40:400], 2: LONG[:500] + LONG[7:900], 3: PROMPTS[1], 4: LONG[11:1500], 5: LONG[:30]}
        for n, ids in texts.items():
            w.start(n, ids, 40, how=True)
            time.sleep(0.01)
        results, _ = w.read(lambda r, _: len(r) == len(texts))
        assert results[1]["stats"]["held_n"] >= 900 and max(len(r["how"]) for r in results.values()) >= 5
        for n, ids in texts.items():
            how = results[n]["how"]
            assert how[0][0] == 0 and all(a < b <= a + len(x) for (a, x), (b, _) in zip(how, how[1:])) and how[-1][0] + len(how[-1][1]) >= len(ids)
            row = []
            for (at, x), (then, _) in zip(how, how[1:] + [[len(ids), 0]]):
                row += x[:then - at]
            assert row == ids
            w.reset()
            twice = w.ask(ids, 40, how=True, repeat=how)
            assert twice["how"] == how and twice["tokens"] == results[n]["tokens"] == today(2048, ids, 40), n


@pytest.mark.parametrize("window", [2048, 32])
@pytest.mark.parametrize("together, ahead", [(1, 1), (1, 2), (4, 1), (4, 2)])
def test_several_answers_at_once_are_those_of_today(own, pairs, today, window, together, ahead):     # noqa: F811
    with Side(own, pairs, window, MP_TEST_TOGETHER=together, MP_TEST_AHEAD=ahead, MP_TURN_MS=5) as w:
        for number, ids in PROMPTS.items():
            got = w.ask(ids, 200, number)
            assert got["tokens"] == today(window, ids, 200) and got["finish_reason"] == "length", number
            assert got["stats"]["held_n"] == 0 and got["stats"]["shared_rounds"] == 0 and 0 < got["stats"]["accepted_n"] < got["stats"]["draft_n"]
        w.reset()
        for number, ids in PROMPTS.items():
            w.start(number, ids, 200)
        results, order = w.read(lambda r, _: len(r) == 4)
        for number, ids in PROMPTS.items():
            assert results[number]["tokens"] == today(window, ids, 200), number
        assert order.index(2) < order.index(3) and (sum(r["stats"]["shared_rounds"] for r in results.values()) > 20) == (together > 1)
        # Each goes on from its own text, also where that is the middle of a round.
        for number, ids in PROMPTS.items():
            more = ids + results[number]["tokens"] + [9, 4]
            got = w.ask(more, 30, number)
            assert got["tokens"] == today(window, more, 30) and got["stats"]["held_n"] == len(more) - 3


@pytest.mark.parametrize("window", [2048, 32])
@pytest.mark.parametrize("together, ahead", [(1, 1), (4, 2)])
def test_a_stop_at_any_moment_changes_nothing_that_follows(own, pairs, today, window, together, ahead):      # noqa: F811
    other = LONG[:400][::-1]
    once = today(window, other, 50)
    goes_on = other + once + [5, 9, 7]
    chance, inside = random.Random(5), 0
    with Side(own, pairs, window, MP_TEST_TOGETHER=together, MP_TEST_AHEAD=ahead) as w:
        read_ms = w.ask(LONG, 1)["stats"]["prompt_ms"]
        for i in range(24):
            reading = i % 3 == 0
            ids = LONG if reading else LONG[:230]
            whole = today(window, ids, 800)
            w.reset()
            assert w.ask(other, 50)["tokens"] == once
            w.start(i, ids, 800)
            seen = [] if reading else [w.line()["id"] for _ in range(chance.randrange(1, 120))]
            time.sleep(chance.random() * (read_ms / 1000 if reading else 0.002))
            w.put(cancel=i)
            while "bytes" in (event := w.line()):
                seen.append(event["id"])
            inside += event["finish_reason"] == "cancelled"
            assert event["tokens"] == seen == whole[:len(seen)]
            same = ids + seen + [5, 9, 7]
            for turn in [("same", "back", "again"), ("back", "same", "again"), ("again", "back", "same")][i//3 % 3]:
                if turn == "same":
                    assert w.ask(same, 30)["tokens"] == today(window, same, 30), (i, len(seen))
                elif turn == "back":
                    got = w.ask(goes_on, 30)
                    assert got["tokens"] == today(window, goes_on, 30) and got["stats"]["held_n"] >= 399, i
                else:
                    assert w.ask(ids, 800)["tokens"] == whole, (i, len(seen))
    assert inside >= 12


@pytest.mark.parametrize("together, ahead", [(1, 1), (1, 2), (4, 1), (4, 2)])
def test_a_model_with_a_state_of_fixed_size(own, pairs, today, together, ahead):     # noqa: F811
    """Each running chat has a state of its own, and every question is read from its beginning. The stand-in refuses a state of another chat, one that
    can't go on from there, and one that was given back. It ends with an error if one is never given back."""
    more = PROMPTS[1] + today(2048, PROMPTS[1], 120) + LONG[11:40]
    with Side(own, pairs, MP_TEST_STATE=1 << 20, MP_TEST_TOGETHER=together, MP_TEST_AHEAD=ahead, MP_TEST_PIECE=300, MP_TURN_MS=5) as w:
        assert not w.info["beginning"] and not w.info["chats_folder"]
        w.put(beginning=dict(rounded=True, predictor="mtp"))
        assert w.line() == {"beginning": False}
        for ids in (PROMPTS[1], more, more):
            got = w.ask(ids, 120)
            assert got["tokens"] == today(2048, ids, 120) and got["stats"]["held_n"] == 0 == got["stats"]["chats_n"]
        for number, ids in PROMPTS.items():
            w.start(number, ids, 200)
        results, _ = w.read(lambda r, _: len(r) == len(PROMPTS))
        for number, ids in PROMPTS.items():
            assert results[number]["tokens"] == today(2048, ids, 200), number
        chance = random.Random(together*10 + ahead)
        for turn in range(12):                                      # some are cancelled, in their prompt, in their answer or before both
            left = {n for n in PROMPTS if chance.random() < 0.5}
            for number, ids in PROMPTS.items():
                w.start(number, ids, 200)
            time.sleep(chance.random()*0.1)
            for number in left:
                w.put(cancel=number)
            results, _ = w.read(lambda r, _: len(r) == len(PROMPTS))
            for number, ids in PROMPTS.items():
                whole = today(2048, ids, 200)
                got = results[number]["tokens"]
                assert got == (whole[:len(got)] if number in left else whole), (turn, number)
        many = {n: LONG[n:n + 150 + 40*n] for n in range(11)}               # more than may have a state
        for number, ids in many.items():
            w.start(number, ids, 60)
        results, _ = w.read(lambda r, _: len(r) == len(many))
        for number, ids in many.items():
            assert results[number]["tokens"] == today(2048, ids, 60) and results[number]["stats"]["chats_bytes"] < 300 << 20, number
        assert w.ask(more, 120)["tokens"] == today(2048, more, 120)
    with Side(own, pairs, 32, MP_TEST_STATE=1 << 20, MP_TEST_TOGETHER=together, MP_TEST_AHEAD=ahead, MP_TURN_MS=5) as w:      # a question comes while another is read in small pieces, when nobody may call the engine
        for turn in range(8):
            w.start(1, PROMPTS[1] + [turn], 20)
            time.sleep(0.004 * turn)
            w.start(2, PROMPTS[2], 20)
            results, _ = w.read(lambda r, _: len(r) == 2)
            assert results[1]["tokens"] == today(32, PROMPTS[1] + [turn], 20) and results[2]["tokens"] == today(32, PROMPTS[2], 20), turn


def test_states_take_at_most_a_gigabyte(own, pairs, today):     # noqa: F811
    """Two of these fit. Everybody else waits, and every answer is whole. The stand-in ends the worker if there is a third."""
    with Side(own, pairs, MP_TEST_STATE=400 << 20, MP_TEST_TOGETHER=4, MP_TURN_MS=5) as w:
        many = {n: LONG[n:n + 150 + 40*n] for n in range(7)}
        for number, ids in many.items():
            w.start(number, ids, 60)
        results, _ = w.read(lambda r, _: len(r) == len(many))
        for number, ids in many.items():
            assert results[number]["tokens"] == today(2048, ids, 60), number


@pytest.mark.parametrize("window", [2048, 32])
@pytest.mark.parametrize("ahead", [1, 2])
def test_a_stop_behind_every_token_and_every_piece(own, pairs, today, window, ahead):      # noqa: F811
    """After each stop the same question again gives what a fresh worker gives, and so does the chat that goes on from where it stopped."""
    ids, reached = LONG[:230], set()
    whole = today(window, ids, 60)
    with Side(own, pairs, window, MP_TEST_AHEAD=ahead, MP_TEST_PIECE=64) as w:
        for count in range(1, 60):                  # stops behind every token, so at the end of every round and in the middle of them
            w.reset()
            w.start(count, ids, 60)
            seen = [w.line()["id"] for _ in range(count)]
            w.put(cancel=count)
            while "bytes" in (event := w.line()):
                seen.append(event["id"])
            assert event["tokens"] == seen == whole[:len(seen)], count
            on = ids + seen + [5, 9, 7]
            for what, expected in ((on, today(window, on, 20)), (ids, whole)) if count % 2 else ((ids, whole), (on, today(window, on, 20))):
                assert w.ask(what, len(expected))["tokens"] == expected, count
        w.reset()
        read_ms = w.ask(LONG, 1)["stats"]["prompt_ms"]
        for i in range(40):                         # and while it reads, at 40 moments from the first piece to the last
            w.reset()
            w.start(100+i, LONG, 30)
            time.sleep(read_ms/1000 * i/40)
            w.put(cancel=100+i)
            while "bytes" in (event := w.line()):
                pass
            got = w.ask(LONG, 30)
            assert got["tokens"] == today(window, LONG, 30), i
            if not event["tokens"]:
                reached.add(got["stats"]["held_n"])
    assert len(reached) >= 6, reached


@pytest.mark.parametrize("together", [1, 4])
def test_a_short_question_goes_first(own, pairs, today, together):       # noqa: F811
    """It ends a long piece of another prompt, which is then read in smaller ones, and it does not wait for a long answer."""
    with Side(own, pairs, MP_TEST_TOGETHER=together, MP_TEST_PIECE=2048, MP_TURN_MS=5) as w:
        alone = w.ask(LONG, 300)
        w.reset()
        w.start(1, LONG, 300)
        time.sleep(alone["stats"]["prompt_ms"] / 4000)
        w.start(2, PROMPTS[2], 5)
        results, order = w.read(lambda r, _: len(r) == 2)
        assert order[:5].count(2) == 5 and results[1]["stats"]["breaks"] == 1
        assert [results[i]["tokens"] for i in (1, 2)] == [today(2048, LONG, 300), today(2048, PROMPTS[2], 5)]
        w.reset()
        w.start(1, LONG, 300)
        w.read(lambda _, o: len(o) == 10)
        w.start(2, PROMPTS[2], 5)
        results, order = w.read(lambda r, _: len(r) == 2)
        assert order.index(2) < 150 and order[-1] == 1
        assert [results[i]["tokens"] for i in (1, 2)] == [today(2048, LONG, 300), today(2048, PROMPTS[2], 5)]


@pytest.mark.parametrize("together", [1, 4])
def test_a_short_question_does_not_wait_for_the_end_of_a_slice(own, pairs, today, together):       # noqa: F811
    with Side(own, pairs, MP_TEST_TOGETHER=together, MP_TURN_MS=10000) as w:
        w.start(1, PROMPTS[1], 1000)
        w.read(lambda _, o: len(o) == 10)
        w.start(2, PROMPTS[2], 5)
        results, order = w.read(lambda r, _: len(r) == 2)
        assert order.index(2) < 200 and order[-1] == 1
        assert [results[i]["tokens"] for i in (1, 2)] == [today(2048, PROMPTS[1], 1000), today(2048, PROMPTS[2], 5)]


@pytest.mark.parametrize("together", [1, 4])
def test_new_questions_make_no_answer_pause_for_two_pieces(own, pairs, today, together):       # noqa: F811
    """Six questions at once, and a long prompt: whoever writes gets a round behind every piece that is read, and a long answer ends although short questions keep coming."""
    with Side(own, pairs, MP_TEST_TOGETHER=together, MP_TURN_MS=1) as w:
        texts = {n: PROMPTS[1 + n % 3][n:] for n in range(1, 7)}
        for n, ids in texts.items():
            w.start(n, ids, 60)
        results, order = w.read(lambda r, _: len(r) == 6)
        begins = [order.index(n) for n in sorted(texts, key=order.index)]
        # the first token of one, then a round of somebody, then the next one's first token
        assert all(b - a >= 2 for a, b in zip(begins, begins[1:])), (begins, order[:60])
        for n, ids in texts.items():
            assert results[n]["tokens"] == today(2048, ids, 60), n
        w.reset()
        w.start(20, PROMPTS[1], 300)
        w.start(21, LONG, 5)
        n, results = 0, {}
        while not {20, 21} <= set(results):
            w.start(n, PROMPTS[2][n % 7:], 3)
            while n not in results:
                event = w.line()
                if "bytes" not in event:
                    results[event["request"]] = event
            n = (n + 1) % 19
            results = {k: v for k, v in results.items() if k in (20, 21)}
        assert results[20]["tokens"] == today(2048, PROMPTS[1], 300) and results[21]["tokens"] == today(2048, LONG, 5)


@pytest.mark.parametrize("together", [1, 4])
def test_short_questions_are_read_behind_each_other_if_that_is_soon_done(own, pairs, today, together):       # noqa: F811
    with Side(own, pairs, MP_TEST_TOGETHER=together, MP_TURN_MS=10000) as w:
        w.ask(LONG, 1)                                          # so it knows how long a piece takes
        w.reset()
        w.start(9, PROMPTS[1], 400)
        w.read(lambda _, o: len(o) == 10)
        texts = {n: LONG[37 + n:37 + n + 40] for n in range(1, 8)}
        for n, ids in texts.items():
            w.start(n, ids, 60)
        results, order = w.read(lambda r, _: len(r) == 8)
        begins = sorted(order.index(n) for n in texts)
        # the first may come before the others are there, and then somebody writes in between
        assert sum(b - a == 1 for a, b in zip(begins, begins[1:])) >= 4, (begins, order[:60])
        for n, ids in texts.items():
            assert results[n]["tokens"] == today(2048, ids, 60), n
        assert results[9]["tokens"] == today(2048, PROMPTS[1], 400)


@pytest.mark.parametrize("files", [False, True])
@pytest.mark.parametrize("room, together", [(40, 4), (30, 4), (24, 4), (24, 1)])
def test_little_room_costs_time_and_no_token(own, pairs, today, tmp_path, room, together, files):       # noqa: F811
    """A limit below what all need. A token counts 10 KB here."""
    with Side(own, pairs, MP_TEST_TOGETHER=together, MP_TURN_MS=5) as w:
        if files:
            w.put(chats_folder=str(tmp_path), most_mb=400, rest_ms=0)
            assert w.line()["chats_folder"] == 0
        for _ in range(2):
            time.sleep(0.3 * files)
            for number, ids in PROMPTS.items():
                w.start(number, ids, 200, chats_mb=room)
            results, _ = w.read(lambda r, _: len(r) == 4)
            for number, ids in PROMPTS.items():
                assert results[number]["tokens"] == today(2048, ids, 200), number
            assert all(r["stats"]["chats_bytes"] <= room << 20 for r in results.values())
        w.start(5, LONG, 10, chats_mb=8)
        assert "memory" in w.read(lambda r, _: 5 in r)[0][5]["invalid"]
        assert w.ask(PROMPTS[2], 5)["tokens"] == today(2048, PROMPTS[2], 5)


@pytest.mark.parametrize("together", [1, 4])
def test_when_the_limit_falls_no_block_goes_while_the_chip_has_it(own, pairs, today, together):       # noqa: F811
    """Above the limit every block that leaves the window goes back at once, and a round ahead may still have it. The engine behind this test looks."""
    with Side(own, pairs, 32, MP_TEST_TOGETHER=together, MP_TEST_BLOCK=16, MP_TURN_MS=5) as w:
        for number in (1, 4):
            w.start(number, PROMPTS[number], 300, chats_mb=64)
        for _ in range(40):
            assert "bytes" in w.line()
        w.start(2, PROMPTS[2], 5, chats_mb=5)           # one of the two fits, and both have more already
        results, _ = w.read(lambda r, _: len(r) == 3)
        for number, count in ((1, 300), (4, 300), (2, 5)):
            assert results[number]["tokens"] == today(32, PROMPTS[number], count), number
    with Side(own, pairs, 32, MP_TEST_TOGETHER=together, MP_TEST_BLOCK=16, MP_TURN_MS=5) as w:      # and while a prompt is read, when nobody may call the engine
        for turn in range(6):
            for number in (1, 4):
                assert w.ask(PROMPTS[number], 20, number)["tokens"] == today(32, PROMPTS[number], 20)
            w.start(3, PROMPTS[3][:900] + [turn], 5, chats_mb=64)
            time.sleep(0.004 * turn)
            w.start(2, PROMPTS[2], 5, chats_mb=5)
            results, _ = w.read(lambda r, _: len(r) == 2)
            assert results[3]["tokens"] == today(32, PROMPTS[3][:900] + [turn], 5) and results[2]["tokens"] == today(32, PROMPTS[2], 5), turn


def test_settings_and_requests_without_a_number_wait(own, pairs, today):     # noqa: F811
    with Side(own, pairs) as w:
        for number in (1, 2, 3):                        # the same question three times at once, and one is not wanted any more
            w.start(number, PROMPTS[4], 200)
        w.put(cancel=2)
        results, _ = w.read(lambda r, _: len(r) == 3)
        assert results[1]["tokens"] == results[3]["tokens"] == today(2048, PROMPTS[4], 200) and results[2]["finish_reason"] == "cancelled"
        w.start(1, PROMPTS[1], 200)
        w.put(reset=True, id=7)
        w.start(4, PROMPTS[4], 200)
        w.start(5, PROMPTS[2], 200)
        w.put(cancel=5)                                 # while it waits behind the reset
        results, _ = w.read(lambda r, _: len(r) == 4)
        assert results[5]["finish_reason"] == "cancelled" and list(results).index(1) < list(results).index(7) < list(results).index(4)
        assert results[4]["stats"]["held_n"] == 0 and results[4]["tokens"] == today(2048, PROMPTS[4], 200)
        w.start(1, PROMPTS[1], 200)
        w.put(ids=PROMPTS[2], max_tokens=5, **REST)
        while "bytes" in (event := w.line()) or event.get("request") == 1:
            pass
        assert event["tokens"] == today(2048, PROMPTS[2], 5)
        for bad in (dict(ids=[], max_tokens=5), dict(ids=[1], max_tokens=5000), dict(ids=[10**6], max_tokens=5), dict(ids=[1], max_tokens=5, audit=True)):
            w.put(**bad)
            assert "invalid" in w.line()


@pytest.mark.parametrize("window", [2048, 32])
def test_chats_with_the_same_beginning_take_it_from_each_other(own, pairs, today, window):       # noqa: F811
    with Side(own, pairs, window) as w:
        begin = LONG[:600]
        for i in range(4):
            ids = begin + [(i*j + 3*j + i) % 90 + 3 for j in range(80)]
            got = w.ask(ids, 30)
            assert got["tokens"] == today(window, ids, 30)
            held = got["stats"]["held_n"]         # with a small window the older rows may be gone
            assert held >= 600 if i and window == 2048 else held in (0, *range(600*(i > 0), 680))
        ids = begin + [(3*j) % 90 + 3 for j in range(80)]       # the first one is still whole
        got = w.ask(ids + today(window, ids, 30) + [9], 10)
        assert got["stats"]["held_n"] >= 680 and got["stats"]["chats_n"] >= 3


@pytest.mark.parametrize("ahead", [1, 2])
def test_an_answer_with_a_seed_stays_the_same(own, pairs, today, ahead):       # noqa: F811
    """Alone, beside others, and after a stop in the middle. The others keep their best tokens."""
    with Side(own, pairs, MP_TEST_AHEAD=ahead, MP_TURN_MS=5) as w:
        ids, warm = PROMPTS[1], dict(temperature=0.8, seed=2**63 + 5)
        alone = w.ask(ids, 200, **warm)["tokens"]
        other = w.ask(ids, 200, **dict(warm, seed=6))["tokens"]
        assert alone != other and today(2048, ids, 200) not in (alone, other)
        w.reset()
        w.start(1, ids, 200, **warm)
        w.start(2, PROMPTS[2], 200)
        w.start(3, ids, 200, **dict(warm, seed=6))
        w.start(4, PROMPTS[4], 200, temperature=0)
        results, _ = w.read(lambda r, _: len(r) == 4)
        assert [results[n]["tokens"] for n in (1, 2, 3, 4)] == [alone, today(2048, PROMPTS[2], 200), other, today(2048, PROMPTS[4], 200)]
        for cut in (1, 30, 77):
            assert w.ask(ids, cut, **warm)["tokens"] == alone[:cut]
            assert w.ask(ids + alone[:cut], 200 - cut, **warm)["tokens"] == alone[cut:]
        for bad in (dict(temperature=-1), dict(top_p=0), dict(min_p=2), dict(top_k=-1)):
            w.put(ids=ids, max_tokens=5, **bad)
            assert "temperature" in w.line()["invalid"]


def test_an_answer_fills_the_context(own, pairs, today):       # noqa: F811
    """Guesses under way need places behind the last token that is allowed."""
    with Side(own, pairs) as w:
        ids = LONG[:3000]
        w.start(1, ids, 4096 - 3000)
        w.start(2, PROMPTS[4][:600], 4096 - 600)
        results, _ = w.read(lambda r, _: len(r) == 2)
        for number, asked in ((1, ids), (2, PROMPTS[4][:600])):
            got = results[number]
            assert got["finish_reason"] == "length" and len(asked + got["tokens"]) == 4096
            assert got["tokens"] == today(2048, asked, 4096 - len(asked))
        assert "invalid" in w.ask(ids, 4096 - 3000 + 1, 3)


def test_more_chats_than_a_round_has_room_for(own, pairs, today):        # noqa: F811
    """Three write in rounds of two. Nobody waits until the others have ended."""
    with Side(own, pairs, MP_TEST_TOGETHER=2, MP_TURN_MS=5) as w:
        asked = {1: PROMPTS[1], 2: PROMPTS[2], 4: PROMPTS[4]}
        for number, ids in asked.items():
            w.start(number, ids, 800)
        results, order = w.read(lambda r, _: len(r) == 3)
        for number, ids in asked.items():
            assert results[number]["tokens"] == today(2048, ids, 800), number
        first_end = min(len(order) - order[::-1].index(n) for n in asked)
        assert all(order[:first_end].count(n) > 200 for n in asked)


@pytest.mark.parametrize("window", [2048, 32])
@pytest.mark.parametrize("ahead", [1, 2])
def test_a_question_that_begins_like_a_running_chat(own, pairs, today, window, ahead):       # noqa: F811
    """It takes what is there while the other one goes on writing behind it, and both stay right."""
    with Side(own, pairs, window, MP_TEST_AHEAD=ahead, MP_TURN_MS=5) as w:
        for after in (1, 20, 90):
            w.reset()
            first = PROMPTS[1]
            whole = today(window, first, 300)
            w.start(1, first, 300)
            w.read(lambda _, o: len(o) == after)
            asked = {2: first, 3: first + whole[:after] + [9, 4], 4: first[:650] + [7, 7, 8]}
            for number, ids in asked.items():
                w.start(number, ids, 60)
            results, _ = w.read(lambda r, _: len(r) == 4)
            assert results[1]["tokens"] == whole
            for number, ids in asked.items():
                assert results[number]["tokens"] == today(window, ids, 60), (after, number)
                assert window == 32 or results[number]["stats"]["held_n"] >= 640, (after, number, results[number]["stats"]["held_n"])


def test_a_request_without_kept_chats_reads_everything(own, pairs, today):       # noqa: F811
    """Neither from a chat that rests nor from one that runs, and nobody goes on from it."""
    ids, more = LONG[:700], dict(chats_mb=0)
    with Side(own, pairs) as w:
        whole = w.ask(ids, 200)["tokens"]
        assert w.ask(ids, 200)["stats"]["held_n"] >= 600
        got = w.ask(ids, 200, **more)
        assert got["tokens"] == whole == today(2048, ids, 200) and got["stats"]["held_n"] == 0
        for number in (1, 2, 3):
            w.start(number, ids, 200, **({} if number == 3 else more))
        results, _ = w.read(lambda r, _: len(r) == 3)
        assert [results[n]["tokens"] for n in (1, 2, 3)] == [whole] * 3
        assert results[1]["stats"]["held_n"] == results[2]["stats"]["held_n"] == 0 and results[3]["stats"]["held_n"] >= 600
        w.reset()
        w.ask(LONG[53:800], 20, **more)
        assert w.ask(LONG[53:800], 20)["stats"]["held_n"] == 0


@pytest.mark.parametrize("name", ["muse", "muse-direct", "muse-odd", "harmony", "qwen"])
def test_words_templates_and_reasoning_through_the_server(own, folder, name):        # noqa: F811
    """The Python engine and the server, unchanged, get the same from both workers."""
    told = []
    for where in (folder, own):
        with Fast(where, folder / f"{name}.gguf", chats_mb=16) as engine, Local(engine) as ours:
            said = [ours.chat(n) for n in (60, 9, 3)] + [ours.chat(60, stream=True)]
            talk = HELLO + [dict(role="assistant", content="Yes"), dict(role="user", content="and now?")]
            told.append((said + [ours.chat(40, talk)], ours.usage["prompt_tokens"], ours.usage["completion_tokens"]))
            assert engine.generate("hi", max_tokens=5)
    assert told[0] == told[1]


def test_an_answer_that_nobody_can_read_is_not_in_the_log(own, folder, tmp_path):        # noqa: F811
    """llama.cpp's chat parser writes such an answer to its log, which the server would copy into its own. Without the worker's line it does come, so this case is the right one."""
    core, line = ROOT / "metalport/gguf/core", "    common_log_set_verbosity_thold(-1);"
    source = (core / "worker.cpp").read_text()
    assert source.count(line) == 1
    (tmp_path / "worker.cpp").write_text(source.replace(line, "    //"))
    include = [f"-I{PIN / d}" for d in ("include", "common", "vendor", "vendor/sheredom", "ggml/include")]
    subprocess.run(["clang++", "-O1", "-std=c++17", "-Wno-deprecated-declarations", *include, f"-I{core}", tmp_path / "worker.cpp", ROOT / "validation/gguf/core/machine_llama.cpp", f"-L{LIBS}",
                    "-lllama-common", "-lllama", "-lggml", "-lggml-base", "-lggml-cpu", f"-Wl,-rpath,{LIBS}", "-o", tmp_path / "talkative"], check=True)
    for program, tells in ((tmp_path / "talkative", True), (own / "metalport-engine", False)):
        with open(tmp_path / "log", "w+b") as log, subprocess.Popen([program, folder / "muse-odd.gguf", "4096", "15", "dflash2"], stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=log) as p:
            assert json.loads(p.stdout.readline())["engine"] == "own"
            p.stdin.write(json.dumps(dict(id=1, messages=HELLO, max_tokens=8, stream=True, reasoning="auto")).encode() + b"\n")
            p.stdin.flush()
            lines = [json.loads(p.stdout.readline())]
            while "stats" not in lines[-1]:
                lines.append(json.loads(p.stdout.readline()))
            time.sleep(0.5)         # llama.cpp writes its log from a thread of its own
            p.stdin.close()
            assert p.wait(20) == 0
            text = (tmp_path / "log").read_text()
        assert "Yes" in json.dumps(lines)       # the user gets it in any case
        assert ("unparsed" in text and "Yes" in text) if tells else text == "", text


@pytest.mark.parametrize("name", ["muse", "muse-direct", "harmony"])
def test_an_answers_silent_beginning_is_guessed(own, folder, name):        # noqa: F811
    """What came before the last answer's first visible text is checked with the next prompt. It changes no answer, right or wrong."""
    asked = dict(messages=HELLO, max_tokens=40, reasoning="auto", predictor="direct", rounded=True, chats_mb=0)
    told = {}
    for guess in (0, 1):
        with Side(own, None, model=folder / f"{name}.gguf", MP_MARKUP=guess) as w:
            told[guess] = [w.whole(dict(asked, **more)) for more in ({}, {}, dict(stream=True), dict(max_tokens=1), dict(max_tokens=2), dict(messages=[dict(role="user", content="hi there " * 150)]))]
    assert [[r[k] for k in ("tokens", "message", "finish_reason")] for r in told[0]] == [[r[k] for k in ("tokens", "message", "finish_reason")] for r in told[1]]
    counts = [r["stats"]["markup_n"] for r in told[1]]
    # The template says itself how an answer with reasoning begins, so that is guessed before there was any answer. These small models write other tokens than
    # their templates for it, all but harmony's first one.
    assert counts[0] == (name == "harmony") <= counts[1] == counts[2] and counts[3] == 0 and counts[4] <= 1 and not any(r["stats"]["markup_n"] for r in told[0])
    assert counts[1] > 0
    # Silent tokens and the first visible one come together, and its text is sent at once.
    with Side(own, None, model=folder / f"{name}.gguf") as w:
        w.whole(asked)
        w.put(id=98, **dict(asked, stream=True))
        events = [w.line()]
        while "bytes" in events[-1]:
            events.append(w.line())
        first = next(i for i, e in enumerate(events) if e.get("parts"))
        assert first <= events[-1]["stats"]["markup_n"] + 1


def test_a_closed_stream_keeps_the_worker(own, folder):        # noqa: F811
    with Fast(own, folder / "muse-long.gguf", chats_mb=16) as engine:
        process = engine._proc
        pieces = engine.stream(HELLO, max_tokens=1700)
        assert next(pieces)
        pieces.close()
        assert engine.generate(HELLO, max_tokens=14) and engine._proc is process


def post(ours, messages, count, stream=True):
    """An open answer of the server. Closing it hangs up."""
    c = http.client.HTTPConnection("127.0.0.1", ours.server.server_port, timeout=60)
    c.request("POST", "/v1/chat/completions", json.dumps(dict(messages=messages, max_tokens=count, stream=stream, stream_options=dict(include_usage=True))), {"Content-Type": "application/json"})
    return c


def heard(answer):
    """The text of a stream, its end and its number of tokens."""
    text, finish, used = [], None, None
    for line in answer:
        if line.startswith(b"data: {"):
            data = json.loads(line[6:])
            assert "error" not in data, data
            used = data.get("usage") or used
            for choice in data["choices"]:
                text += [(k, v) for k, v in choice["delta"].items() if k != "role"]
                finish = choice["finish_reason"] or finish
    return ["".join(v for k, v in text if k == kind) for kind in ("reasoning_content", "content")], finish, used and used["completion_tokens"]


@pytest.mark.parametrize("together", [1, 4])
def test_the_server_answers_several_at_once(own, folder, together, monkeypatch):        # noqa: F811
    """Each gets what it gets alone, also if one of them hangs up while it reads or writes, or if somebody deletes all chats in between."""
    monkeypatch.setenv("MP_TEST_TOGETHER", str(together))
    talks = {n: [dict(role="user", content=f"{n} tell me {w} " * (3 + 40*(n == 2)))] for n, w in enumerate(("more", "less", "all", "why", "how"))}
    with Fast(own, folder / "muse-long.gguf", chats_mb=64) as engine, Local(engine) as ours:
        assert engine.several
        alone = {n: heard(post(ours, talk, 90).getresponse()) for n, talk in talks.items()}
        assert all(a[1] == "length" and a[2] == 90 for a in alone.values())
        for gone in (None, 0, 2):
            for after in (0, 1, 30):
                engine.reset()
                process, got = engine._proc, {}
                started = threading.Barrier(len(talks) + 1)

                def client(n):
                    c = post(ours, talks[n], 90 if n != gone else 1500)
                    started.wait()
                    if n == gone and not after:
                        time.sleep(0.01)
                        c.close()
                        return
                    answer = c.getresponse()
                    if n == gone:
                        for _ in range(2*after):
                            answer.readline()
                        answer.close()
                        c.close()
                    else:
                        got[n] = heard(answer)
                threads = [threading.Thread(target=client, args=(n,)) for n in talks]
                for t in threads:
                    t.start()
                started.wait()
                began = time.monotonic()
                if after == 1:
                    engine.reset()
                for t in threads:
                    t.join(60)
                assert got == {n: a for n, a in alone.items() if n != gone}, (gone, after)
                engine.reset()      # it waits for all that still run, so the one that hung up has ended too
                assert time.monotonic() - began < 30 and engine._proc is process


@pytest.mark.parametrize("together", [1, 4])
def test_the_server_passes_temperature_and_seed_on(own, pairs, together, monkeypatch):        # noqa: F811
    """Alone and side by side. Who names nothing gets the best tokens, as before."""
    monkeypatch.setenv("MP_TEST_TOGETHER", str(together))
    asked = {"plain": {}, "cold": dict(temperature=0, top_p=0.5, top_k=3, seed=9), "none": dict(temperature=None, seed=None), "one": dict(temperature=1.5, top_k=1, seed=5), "little": dict(temperature=1.5, top_p=1e-6, seed=5),
             "warm": dict(temperature=1, seed=5), "other": dict(temperature=1, seed=2**64 - 1), "hot": dict(temperature=2, seed=5), "few": dict(temperature=2, top_k=3, top_p=0.9, seed=5)}

    def post(ours, stream=False, **more):
        c = http.client.HTTPConnection("127.0.0.1", ours.server.server_port, timeout=60)
        c.request("POST", "/v1/chat/completions", json.dumps(dict(messages=HELLO, max_tokens=60, stream=stream, **more)), {"Content-Type": "application/json"})
        answer = c.getresponse()
        if answer.status != 200:
            return answer.status, json.loads(answer.read())["error"]["message"]
        if stream:
            return heard(answer)[0]
        message = json.loads(answer.read())["choices"][0]["message"]
        return [message.get("reasoning_content", ""), message["content"]]
    with Fast(own, pairs / "2048/target.gguf", chats_mb=64) as engine, Local(engine) as ours:
        assert engine.samples
        alone = {k: post(ours, **v) for k, v in asked.items()}
        assert any(alone["plain"])
        assert alone["plain"] == alone["cold"] == alone["none"] == alone["one"] == alone["little"]
        assert len({json.dumps(alone[k]) for k in ("plain", "warm", "other", "hot", "few")}) == 5, alone
        for stream in (False, True):
            got = {}
            threads = [threading.Thread(target=lambda k=k, v=v: got.update({k: post(ours, stream, **v)})) for k, v in asked.items()]
            for t in threads:
                t.start()
            for t in threads:
                t.join(60)
            assert got == alone, stream
        assert len({json.dumps(post(ours, temperature=1)) for _ in range(4)}) > 1       # no seed: each answer has its own
        for name, values in dict(temperature=(-0.1, 2.1, "1", True, float("nan")), top_p=(0, 1.1, "x"), top_k=(-1, 0.5, 2**31), seed=(-1, 1.5, 2**64, "a")).items():
            for value in values:
                code, message = post(ours, **{"temperature": 1, name: value})
                assert code == 400 and name in message and "from 0" in message or name == "top_p" and "above 0" in message, (name, value, message)
        assert post(ours, presence_penalty=1)[0] == 400 and post(ours, **asked["warm"]) == alone["warm"]


@pytest.fixture(scope="module")
def talks(folder):       # noqa: F811
    """A model with a short reasoning and an answer without end, in which a character comes in two tokens."""
    template, script = PIN / "models/templates/Qwen3.5-4B.jinja", chain("\n", "Hm", "\n</think>\n\n", "Yes", " sir", "0xc3", "0xa9", ", ", "Yes")
    subprocess.run([sys.executable, "-B", ROOT / "validation/gguf/t_draft_tiny.py", PIN / "gguf-py", "script", folder / "talks.gguf", template,
                    json.dumps(dict(script=script, special=["<|endoftext|>", "<|im_end|>", "<|im_start|>"]))], check=True)
    return folder / "talks.gguf"


@pytest.mark.parametrize("name", ["talks", "muse-long", "2048/target"])
def test_a_stop_text_ends_an_answer_and_nobody_sees_it(own, folder, pairs, talks, name):        # noqa: F811
    """Every cut of the answer as stop text, also inside a token, across tokens and in the last piece. With and without the reasoning apart, streamed or not."""
    chance = random.Random(4)
    with Side(own, None, model=folder / f"{name}.gguf") as w:
        for reasoning in ("auto", "raw"):
            asked = dict(messages=HELLO, max_tokens=60, reasoning=reasoning, predictor="mtp", rounded=True, chats_mb=64)
            whole = w.whole(asked)
            text = whole["message"]["content"] if "message" in whole else whole["text"]
            if name == "muse-long" and reasoning == "auto":             # it never gets behind its reasoning, and stop texts are not looked for in there
                thought = whole["message"]["reasoning_content"]
                assert not text and len(thought) > 5
                same = w.whole(dict(asked, stop_texts=[thought[2:5], thought[-3:]]))
                assert same["message"] == whole["message"] and same["tokens"] == whole["tokens"] and same["finish_reason"] == whole["finish_reason"]
                continue
            assert len(text) > 5
            tried = 0
            for _ in range(80):
                at = chance.randrange(len(text))
                stops = [text[at:at + chance.randrange(1, 8)], *(["never there"] if at % 2 else []), *([text.rstrip("\ufffd")[-3:]] if at % 3 else []), text[at:at + 2] + "\u0001"]
                if "\ufffd" in "".join(stops):                          # part of a character: no text of a request
                    continue
                tried += 1
                # who is whole first, and of those the longest
                end, begin = min((text.find(s) + len(s), text.find(s)) for s in stops if s in text)
                w.put(id=98, **dict(asked, stop_texts=stops, stream=bool(at % 5)))
                seen, raw = "", b""
                while "bytes" in (event := w.line()):
                    seen, raw = seen + event.get("parts", {}).get("content", ""), raw + bytes(event["bytes"])
                shown = event["message"]["content"] if "message" in event else event["text"]
                assert shown == text[:begin] and event["finish_reason"] == "stop", (stops, text)
                assert event["tokens"] == whole["tokens"][:len(event["tokens"])]
                if at % 5:
                    assert (seen if "message" in event else raw.decode()) == shown, (stops, text)
            assert tried > 20
            near = w.whole(dict(asked, stop_texts=[text[-4:] + "!", "never there"], stream=True))       # what was held back comes at the end
            assert (near["message"]["content"] if "message" in near else near["text"]) == text and near["finish_reason"] == whole["finish_reason"] and near["tokens"] == whole["tokens"]
            assert w.whole(asked)["tokens"] == whole["tokens"]


def test_settings_that_change_nothing_and_stop_texts_through_the_server(own, folder, talks, monkeypatch):        # noqa: F811
    """Many chat programs send all of these with every request."""
    def ask(ours, **more):
        c = http.client.HTTPConnection("127.0.0.1", ours.server.server_port, timeout=60)
        c.request("POST", "/v1/chat/completions", json.dumps({**dict(messages=HELLO, max_tokens=60), **more}), {"Content-Type": "application/json"})
        answer = c.getresponse()
        if more.get("stream") and answer.status == 200:
            return heard(answer)[:2]
        said = json.loads(answer.read())
        return (answer.status, said["error"]["message"]) if answer.status != 200 else ([said["choices"][0]["message"].get("reasoning_content", ""), said["choices"][0]["message"]["content"]], said["choices"][0]["finish_reason"])
    neutral = dict(presence_penalty=0, frequency_penalty=0.0, n=1, logprobs=False, top_logprobs=None, stop=None, tools=[], tool_choice="auto", response_format={"type": "text"}, logit_bias={}, user="someone", stream_options=None, temperature=0)
    for where in (folder, own):
        with Fast(where, talks, chats_mb=16) as engine, Local(engine) as ours:
            plain = ask(ours)
            assert plain == ask(ours, **neutral) == ask(ours, **dict.fromkeys(neutral)) == ask(ours, stop=[]) == ask(ours, stop="")
            talk = [dict(role="system", content="Be  kind.\n"), dict(role="user", content=" one\n two"), dict(role="assistant", content="Yes"), dict(role="user", content="and now? ")]
            apart = [dict(m, content=[dict(type="text", text=m["content"][:2]), dict(type="text", text=m["content"][2:])], name=None) for m in talk]
            seen = []
            for messages in (talk, apart):          # the template makes the same tokens of both
                pieces, kept = engine._exchange, []
                monkeypatch.setattr(engine, "_exchange", lambda req, result=None, stop=None: (kept.append(result), pieces(req, result, stop))[1])
                seen.append((ask(ours, messages=messages), kept[0]["input_ids"]))
                monkeypatch.setattr(engine, "_exchange", pieces)
            assert seen[0] == seen[1] and len(seen[0][1]) > 20
            code, message = ask(ours, messages=[dict(role="user", content=[dict(type="image_url", image_url=dict(url="x"))])])
            assert code == 400 and "image_url" in message
            for more, word in ((dict(presence_penalty=0.5), "penalty"), (dict(frequency_penalty=-1), "penalty"), (dict(tools=[{"type": "function"}]), "Tools"), (dict(logprobs=True), "logprobs"), (dict(n=2), "n=1"), (dict(mirostat=1), "mirostat")):
                code, message = ask(ours, **more)
                assert code == 400 and (word in message or where == folder), message
            if where == folder:
                assert ask(ours, stop="x")[0] == 400
                continue
            text = plain[0][1]
            assert len(text) > 12 and plain[0][0]
            for stop in (text[4:7], [text[9:12], text[4:7]], [text[4:7], "a", "b", "c"][:2]):
                for stream in (False, True):
                    got = ask(ours, stop=stop, stream=stream)
                    assert got == ([plain[0][0], text[:min(text.find(s) for s in ([stop] if isinstance(stop, str) else stop) if s in text)]], "stop")
            for bad in (5, [1], ["a", "b", "c", "d", "e"]):
                code, message = ask(ours, stop=bad)
                assert code == 400 and "stop" in message


def test_todays_worker_still_refuses_a_temperature(folder):        # noqa: F811
    with Fast(folder, folder / "muse.gguf") as engine, Local(engine) as ours:
        for more, message in ((dict(temperature=0.5), "Use model metalport, temperature 0 and n=1"), (dict(top_p=0.5), "Only text chat, greedy selection and one completion are supported"), (dict(seed=1), "Only text chat, greedy")):
            c = http.client.HTTPConnection("127.0.0.1", ours.server.server_port, timeout=60)
            c.request("POST", "/v1/chat/completions", json.dumps(dict(messages=HELLO, max_tokens=5, **more)), {"Content-Type": "application/json"})
            answer = c.getresponse()
            assert answer.status == 400 and message in json.loads(answer.read())["error"]["message"]
        with pytest.raises(ValueError, match="best token"):
            engine.generate("hi", max_tokens=5, choice=dict(temperature=1))


def test_when_the_worker_ends_every_request_hears_it_and_the_next_one_works(own, folder):        # noqa: F811
    with Fast(own, folder / "muse-long.gguf", chats_mb=64) as engine:
        whole, heard_it = engine.generate(HELLO, max_tokens=30), []
        begun = threading.Barrier(4)

        def ask():
            pieces = engine.stream(HELLO, max_tokens=1700)
            next(pieces)
            begun.wait()
            try:
                list(pieces)
            except RuntimeError as exc:
                heard_it.append(str(exc))
        threads = [threading.Thread(target=ask) for _ in range(3)]
        for t in threads:
            t.start()
        begun.wait()
        engine._proc.kill()
        for t in threads:
            t.join(20)
        assert len(heard_it) == 3 and all("exited early" in why for why in heard_it)
        again = []
        threads = [threading.Thread(target=lambda: again.append(engine.reopen())) for _ in range(3)]
        for t in threads:
            t.start()
        for t in threads:
            t.join(30)
        assert sorted(again) == [False, False, True] and engine.generate(HELLO, max_tokens=30) == whole


def test_the_beginning_is_read_before_the_first_question(own, pairs, today):     # noqa: F811
    with Side(own, pairs) as w:
        plain = dict(messages=[dict(role="user", content="Hello you")], max_tokens=20, **REST)
        w.put(id=1, **plain)
        fresh = w.read(lambda r, _: 1 in r)[0][1]
        assert fresh["stats"]["held_n"] == 0 and fresh["tokens"] == today(2048, fresh["input_ids"], 20)
        w.reset()
        w.put(beginning=dict(rounded=True, predictor="mtp", rest_ms=0, every_ms=20))
        assert w.line() == {"beginning": True}
        time.sleep(0.3)
        for number in (2, 3):
            w.put(id=number, **dict(plain, messages=[dict(role="user", content="Hello you" + " too"*number)]))
            got = w.read(lambda r, _: number in r)[0][number]
            assert got["tokens"] == today(2048, got["input_ids"], 20) and got["stats"]["held_n"] >= 32

    with Side(own, pairs) as w:         # right after the start it waits for no rest
        w.put(beginning=dict(rounded=True, predictor="mtp", rest_ms=5000))
        assert w.line() == {"beginning": True}
        time.sleep(0.3)
        got = w.whole(plain)
        assert got["tokens"] == fresh["tokens"] and got["stats"]["held_n"] >= 32


def folder_of(w, folder, most_mb=400, **more):
    w.put(**dict(dict(chats_folder=str(folder), most_mb=most_mb, rest_ms=20, build="a"), **more))
    found = w.line()
    return found["chats_folder"], found["usable"]


def until(true, seconds=10):
    end = time.monotonic() + seconds
    while not true():
        assert time.monotonic() < end
        time.sleep(0.01)


@pytest.mark.parametrize("window", [2048, 32])
def test_chats_in_files_outlive_the_worker(own, pairs, today, tmp_path, window):       # noqa: F811
    place = tmp_path / "a" / "chats"
    def names():
        return sorted(place.glob("*.mpchat"))
    first = {n: PROMPTS[n] + today(window, PROMPTS[n], 40) + [9, 4] for n in (1, 3, 4)}
    with Side(own, pairs, window) as w:
        assert folder_of(w, place) == (0, 0)
        for n, ids in PROMPTS.items():
            w.ask(ids, 40, n)
        until(lambda: len(names()) == 3)                # number 2 is too short to be worth a file
        w.ask(first[1], 40)                             # written at the end, into the file of the same chat
    assert len(names()) == len(list(place.iterdir())) == 3
    assert place.stat().st_mode & 0o777 == 0o700 and all(f.stat().st_mode & 0o777 == 0o600 for f in names())
    with Side(own, pairs, window) as w:
        assert folder_of(w, place, build="b") == (3, 0)
        assert w.ask(first[1], 5)["stats"]["held_n"] == 0
        w.put(reset=True, keep_files=True)
        assert w.line() == {"reset": True}
        assert folder_of(w, place) == (3, 3)
        assert w.ask(first[3], 40, cache_salt="x")["stats"]["held_n"] == 0                      # of somebody else
        assert w.ask(first[3], 40, chats_mb=0)["stats"]["file_n"] == 0                          # not wanted
        w.put(reset=True, keep_files=True)
        assert w.line() == {"reset": True}
        for n, ids in ((3, first[3]), (4, first[4]), (1, first[1] + today(window, first[1], 40) + [5, 9])):
            w.start(n, ids, 40)                         # all at once, each from its file
        got, _ = w.read(lambda r, _: len(r) == 3)
        for n, ids in ((3, first[3]), (4, first[4]), (1, first[1] + today(window, first[1], 40) + [5, 9])):
            assert got[n]["tokens"] == today(window, ids, 40), n
            assert got[n]["stats"]["from_file"] and got[n]["stats"]["held_n"] == len(ids) - 3, (n, got[n]["stats"]["held_n"], len(ids))
    damaged = max(names(), key=lambda f: f.stat().st_size)
    damaged.write_bytes(damaged.read_bytes()[:-20000])
    with Side(own, pairs, window) as w:
        folder_of(w, place)
        for n, ids in PROMPTS.items():
            assert w.ask(ids, 40, n)["tokens"] == today(window, ids, 40)
        until(lambda: names())
        w.reset()
        assert not list(place.iterdir())
        w.ask(PROMPTS[1], 40)
        until(lambda: names())                          # and it goes on
    with Side(own, pairs, 32 if window == 2048 else 2048) as w:
        assert folder_of(w, place) == (1, 0)            # another model


def test_a_worker_that_is_killed_leaves_whole_files(own, pairs, today, tmp_path):       # noqa: F811
    """At any moment while it writes. The next one reads what is there, and every token is right. A file gets its name only when it is whole, so each chat
    with such a file has to be found again, without exception. How many are whole in time depends on the disk."""
    chance, found, cut = random.Random(3), 0, 0

    def whole():        # the chats with a whole file, by the text in it. Prompt 3 has prompt 1 inside
        texts = {n: array.array("i", PROMPTS[n]).tobytes() for n in (3, 1)}
        return {next((n for n in (3, 1) if texts[n] in data), 0) for data in (p.read_bytes() for p in tmp_path.glob("*.mpchat"))}
    for i in range(48):
        if i >= 12 and found >= 4:
            break
        before, parts, said = whole(), len(list(tmp_path.glob("*.part"))), []
        assert 0 not in before, "a whole file without one of these texts"
        cut += parts
        w = Side(own, pairs)
        folder_of(w, tmp_path, rest_ms=0)
        for n in (1, 3):
            ids = PROMPTS[n] + (today(2048, PROMPTS[n], 40) + [9, 4] if i % 2 else [])
            got = w.ask(ids, 40, n)
            assert got["tokens"] == today(2048, ids, 40), (i, n)
            again = got["stats"]["from_file"]
            found += again
            said.append(f"chat {n}: {'whole file, ' + ('found' if again else 'NOT FOUND') if n in before else 'found without a whole file' if again else 'no whole file'}")
            # one that was written by this worker, before this question, would be in memory
            assert again == (n in before), (i, n, said)
        wait = chance.random() * 0.03 * (1 + i // 12)           # a busy disk takes longer for a file
        time.sleep(wait)
        w.p.kill()
        w.p.wait()
        w.p.stdin.close()
        print(f"round {i}: {', '.join(said)} | files cut by the kill before: {parts} | killed {wait*1e3:.0f} ms after the answer")
    print(f"found again: {found}, files cut: {cut}")
    assert found >= 4


def test_more_chats_than_memory_has_room_for_come_back_from_files(own, pairs, today, tmp_path):       # noqa: F811
    """Memory for one of them, and four take turns."""
    talks = [PROMPTS[1][i:] + PROMPTS[4] for i in range(4)]
    with Side(own, pairs) as w:
        folder_of(w, tmp_path, rest_ms=0)
        for turn in range(3):
            for i, ids in enumerate(talks):
                got = w.ask(ids, 30, chats_mb=18)
                assert got["tokens"] == today(2048, ids, 30) and got["stats"]["chats_bytes"] <= 18 << 20
                assert got["stats"]["from_file"] == (turn > 0) and got["stats"]["held_n"] == (len(ids) - 3 if turn else 0), (turn, i)
                talks[i] = ids + got["tokens"] + [9, 4]
                time.sleep(0.15)
        assert len(list(tmp_path.glob("*.mpchat"))) == 4


@pytest.mark.parametrize("window", [2048, 32])
@pytest.mark.parametrize("together", [1, 4])
def test_answers_are_read_before_the_next_questions(own, pairs, today, window, together):       # noqa: F811
    """Without its reasoning an answer is another text than the one that was written. Two chats at once, and then only their questions are new."""
    told = {}
    for ahead in (0, 64):
        with Side(own, pairs, window, MP_TEST_TOGETHER=together, MP_TURN_MS=5) as w:
            talks, told[ahead] = {1: [], 2: []}, []
            for turn in range(3):
                for n, talk in talks.items():
                    talk.append(dict(role="user", content=f"Question {turn} of chat {n}. " * 9))
                    w.put(id=n, messages=talk, max_tokens=90, reasoning="auto", read_ahead=ahead, **REST)
                got, _ = w.read(lambda r, _: len(r) == 2)
                for n, talk in talks.items():
                    r = got[n]
                    told[ahead].append((r["input_ids"], r["tokens"], r["stats"]["fresh_n"]))
                    assert r["tokens"] == today(window, r["input_ids"], 90), (turn, n)
                    talk.append(dict(role="assistant", content=(r.get("message") or {}).get("content") or r["text"]))
                assert sum(r["stats"]["ahead_n"] for r in got.values()) == 0 or (ahead and turn)
                time.sleep(0.5)
    question = len(told[0][0][0])
    assert [x[:2] for x in told[0]] == [x[:2] for x in told[64]]
    assert all(new < question for _, _, new in told[64][2:]) and all(a[2] > b[2] for a, b in zip(told[0][2:], told[64][2:])), [[x[2] for x in told[a]] for a in told]


def test_a_question_ends_the_reading_ahead(own, pairs, today):       # noqa: F811
    """At any moment, of the same chat or of another one. What was read by then counts, and the rest is read later."""
    chance, some = random.Random(8), 0
    with Side(own, pairs) as w:
        for i in range(25):
            talk = [dict(role="user", content=f"Question {i}. " * 9)]
            w.reset()
            w.put(id=1, messages=talk, max_tokens=700, reasoning="auto", read_ahead=16, **REST)
            r = w.read(lambda r, _: 1 in r)[0][1]
            talk += [dict(role="assistant", content=(r.get("message") or {}).get("content") or r["text"]), dict(role="user", content="And now?")]
            time.sleep(0.1 + chance.random() * 0.15)
            if i % 2:
                assert w.ask(PROMPTS[2], 9)["tokens"] == today(2048, PROMPTS[2], 9)
            w.put(id=2, messages=talk, max_tokens=20, reasoning="auto", read_ahead=16, **REST)
            r = w.read(lambda r, _: 2 in r)[0][2]
            assert r["tokens"] == today(2048, r["input_ids"], 20), i
            some += 0 < r["stats"]["ahead_n"]
    assert some > 5


def test_files_of_other_weights_or_kernels_are_refused(own, pairs, today, tmp_path):       # noqa: F811
    """Of the same shape, name, size and date. Otherwise an answer would go on from rows that another model made."""
    place, kernels = tmp_path / "chats", tmp_path / "kernels"
    (kernels / "deep").mkdir(parents=True)
    (kernels / "deep/a.metal").write_text("rows, then heads")
    models = [tmp_path / n / "model.gguf" for n in "ab"]
    raw = (pairs / "2048/target.gguf").read_bytes()
    for path, weights in zip(models, (raw, raw[:-4] + bytes(b ^ 1 for b in raw[-4:]))):
        path.parent.mkdir()
        path.write_bytes(weights)
        os.utime(path, (1, 1))
    def found(model, draft=models[0]):
        with Side(own, None, model=model, MP_KERNELS=kernels, MP_DRAFT_MODEL=draft) as w:
            return folder_of(w, place)
    with Side(own, None, model=models[0], MP_KERNELS=kernels, MP_DRAFT_MODEL=models[0]) as w:
        folder_of(w, place)
        w.ask(PROMPTS[1], 40)
    assert found(models[0]) == (1, 1) and found(models[1]) == found(models[0], models[1]) == (1, 0)
    (kernels / "deep/a.metal").write_text("heads, then rows")
    assert found(models[0]) == (1, 0)


@pytest.mark.parametrize("name", ["muse", "harmony", "qwen"])
def test_reading_ahead_goes_on_in_the_same_chat(own, folder, name):        # noqa: F811
    """Also where the next question does not repeat the end of the last prompt, because that opens the reasoning."""
    told = {}
    for ahead in (0, 32):
        with Side(own, None, model=folder / f"{name}.gguf") as w:
            talk, told[ahead] = [], []
            for turn in range(4):
                talk.append(dict(role="user", content=f"Question {turn}. " * 9))
                r = w.whole(dict(REST, messages=talk, max_tokens=40, reasoning="auto", read_ahead=ahead))
                told[ahead].append((r["input_ids"], r["tokens"], r["message"]))
                if ahead and turn:
                    new = len(r["input_ids"]) - len(told[ahead][-2][0])
                    assert r["stats"]["ahead_n"] >= 8 and r["stats"]["fresh_n"] < new, (turn, r["stats"], new)
                    assert r["stats"]["chats_n"] <= 1, turn            # those that rest: at most the first, which has its reasoning
                talk.append(dict(role="assistant", content=r["message"]["content"] or "Yes, and this is a longer answer."))
                time.sleep(0.3)
    assert told[0] == told[32]
