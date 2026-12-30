"""The question test for rounding Muse builds: right answers, the judge on a tiny model on the CPU, and the evaluation."""
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys

import pytest

from validation.gguf import t_muse_questions as quiz

ROOT = Path(__file__).resolve().parents[1]
PIN = Path(os.environ.get("MP_TEST_METAL_SRC", ROOT / ".cache/qwen4-bench/iq4-60/llama.cpp-b13044/ggml/src/ggml-metal")).parents[2]
LIBS = Path(os.environ.get("METALPORT_CPU_LIBS", ROOT / ".cache/muse-draft/cpu/bin"))
ALL = {k: [1, 2, 3] for k in quiz.KINDS}


def solve(text, question):
    """A second solver that sees only the text, as the model does."""
    staff = re.findall(r"^(\w+ \w+), (\w+): desk (\d+), code (\w+), floor (\d+)$", text, re.M)
    orders = re.findall(r"^order (\d+): amount (\d+), city (\w+), units (\d+), status (\w+)$", text, re.M)
    if m := re.fullmatch(r"What is the code of (.+) in (\w+)\?", question):
        [out] = [c for p, month, _, c, _ in staff if (p, month) == m.groups()]
    elif m := re.fullmatch(r"On which floor is the person with the code (\w+)\?", question):
        [out] = [f for *_, c, f in staff if c == m[1]]
    elif m := re.fullmatch(r"Which desk does the person with the code (\w+) have in (\w+)\?", question):
        [who] = [p for p, _, _, c, _ in staff if c == m[1]]
        [out] = [d for p, month, d, _, _ in staff if (p, month) == (who, m[2])]
    elif m := re.fullmatch(r"What is the number of the order from (\w+) with the (\w+) amount\?", question):
        amounts = {int(a): i for i, a, c, _, _ in orders if c == m[1]}
        out = amounts[max(amounts) if m[2] == "largest" else min(amounts)]
    elif m := re.fullmatch(r"How many orders from (\w+) have the status (\w+)\?", question):
        out = sum((c, s) == m.groups() for _, _, c, _, s in orders)
    elif question.startswith("How many units"):
        out = sum(int(u) for i, _, _, u, _ in orders if i in re.findall(r"\d+", question))
    elif m := re.fullmatch(r"What does (\w+) hold after step (\d+)\?", question):
        holds = dict(re.findall(r"(\w+) holds the (\w+)", text))
        for n, a, b in re.findall(r"^Step (\d+): (\w+) and (\w+) swap what they hold\.$", text, re.M):
            if int(n) <= int(m[2]):
                holds[a], holds[b] = holds[b], holds[a]
        out = holds[m[1]]
    elif m := re.fullmatch(r"You are in room (\d+) and go through the exit (.+)\. In which room are you then\?", question):
        exits, out = dict(re.findall(r"exit of room (\d+) leads to room (\d+)", text)), m[1]
        for _ in range(["once", "twice", "three times"].index(m[2]) + 1):
            out = exits[out]
    else:
        m = re.fullmatch(r"What does (f\d+)\((\d+), (\d+)\) return\?", question)
        space = {}
        exec(text[text.index("def "):text.index("\n\nQuestions about")], space)
        out = space[m[1]](int(m[2]), int(m[3]))
    return str(out)


def test_every_answer_follows_from_the_text():
    asked = 0
    for index in range(12):
        c = quiz.case("test", index, ALL, 3)
        examples = re.findall(r"^Q: (.*)\nA: (.*)$", c["text"], re.M)
        assert len(examples) == len(quiz.KINDS)
        some = examples + [(q["question"].removeprefix("Q: ").removesuffix("\nA:"), q["answer"].strip()) for q in c["questions"]]
        assert len({q for q, _ in some}) == len(some)
        for q, a in some:
            assert solve(c["text"], q) == a, q
            asked += 1
    assert asked == 12*(7 + 63)


def test_texts_repeat_and_differ():
    a = quiz.case("test", 1, ALL, 1)
    assert a == quiz.case("test", 1, ALL, 1)
    assert a["text"] != quiz.case("test", 2, ALL, 1)["text"] != quiz.case("other", 2, ALL, 1)["text"]
    assert quiz.case("test", 1, {"swap": [2]}, 1)["questions"] == [q for q in a["questions"] if (q["kind"], q["level"]) == ("swap", 2)]


@pytest.mark.skipif(not (LIBS / "libllama.dylib").exists() or not PIN.exists() or not shutil.which("clang++"), reason="needs the CPU build and the pinned sources")
def test_the_judge_reads_shared_and_whole_texts_alike(tmp_path):
    subprocess.run([sys.executable, "-B", ROOT / "validation/gguf/t_draft_tiny.py", PIN / "gguf-py", tmp_path / "target.gguf", tmp_path / "draft.gguf", "6", "pair"], check=True)
    subprocess.run(["clang++", "-std=c++17", "-O2", "-I", PIN / "include", "-I", PIN / "ggml/include", ROOT / "validation/gguf/t_muse_questions.cpp", "-L", LIBS, "-lllama", "-lggml", "-lggml-base",
                    "-Wl,-rpath," + str(LIBS), "-o", tmp_path / "judge"], check=True)
    # The tiny model knows seven words, the bytes 0 to 6. Ask for each of them, so some answers are right.
    words = "".join(map(chr, range(7)))
    cases = [dict(id=f"t/{t}", text=(words[t:] + words[:t])*30, questions=[dict(kind="k", level=1, question=words[q % 7] + words[t], answer=w) for q in range(3) for w in words]) for t in range(3)]
    quiz.write(cases, tmp_path / "cases")
    run = lambda how: quiz.read(subprocess.run([tmp_path / "judge", tmp_path / "target.gguf", tmp_path / "cases", how, "0"], text=True, capture_output=True, check=True).stdout.splitlines(), cases)
    shared, alone = run("shared"), run("alone")
    assert [r["right"] for r in shared] == [r["right"] for r in alone]
    assert max(abs(a["logprob"] - b["logprob"]) for a, b in zip(shared, alone)) < 1e-3
    for t in cases:       # of seven different next words exactly one is the first choice
        mine = [r for r in shared if r["text"] == t["id"]]
        assert [sum(r["right"] for r in mine[i:i + 7]) for i in (0, 7, 14)] == [1, 1, 1]
        assert all((r["margin"] > 0) == r["right"] == (r["wrong"] == "") for r in mine)
    assert len({r["digest"] for r in shared}) > 3


def rows(right, chance=-1.0, texts=40, each=21):
    """right(text, question) says whether an answer is right."""
    return [dict(text=f"main/{t}", kind=list(quiz.KINDS)[q % 7], level=1, number=q, tokens=3, right=right(t, q), logprob=chance, margin=0, digest="", wrong="") for t in range(texts) for q in range(each)]


def test_limits():
    base = rows(lambda t, q: (t + q) % 3 > 0)
    equal = quiz.compare(base, base)
    assert equal["passed"] and equal["points"] == 0 == equal["points_error"] and equal["questions"] == 840
    # Ten lost and ten won answers pass, 40 lost ones (4.8 points) do not. Lower probabilities alone are only reported.
    even = quiz.compare(base, rows(lambda t, q: (t + q) % 3 > 0 if q > 1 or t >= 30 else (t + q) % 3 == 0 if q == t % 2 and t < 20 else (t + q) % 3 > 0, -1.1))
    assert even["lost"] and even["won"] and even["passed"] and even["logprob"] == -0.1
    worse = quiz.compare(base, rows(lambda t, q: (t + q) % 3 > 0 and q != (1 if t % 3 != 2 else 0)))
    assert worse["lost"] == 40 and worse["points"] == round(-4000/840, 2) and not worse["passed"]
    assert not quiz.compare(base[:420], base[:420])["passed"]        # too few questions
    with pytest.raises(ValueError):
        quiz.compare(base, base[::-1])


def test_errors_of_one_text_count_together():
    """The same 24 lost answers say less when they come from two texts."""
    base = rows(lambda t, q: True)
    spread, together = quiz.compare(base, rows(lambda t, q: t >= 24 or q != 5)), quiz.compare(base, rows(lambda t, q: t >= 2 or q >= 12))
    assert spread["lost"] == together["lost"] == 24
    assert together["points_error"] > 3*spread["points_error"]


def test_level_choice():
    share = {k: (.95, .7, .3) for k in quiz.KINDS} | {"total": (.1, .05, 0), "count": (1, 1, 1), "rooms": (.8, .5, .1)}
    got = [dict(kind=k, level=n, right=i < 20*share[k][n - 1]) for k in quiz.KINDS for n in (1, 2, 3) for i in range(20)]
    levels, shares = quiz.choose(got)
    assert levels == {"register": [2], "largest": [2], "swap": [2], "program": [2], "rooms": [2]}
    assert shares["rooms"] == {1: .8, 2: .5, 3: .1}


def test_a_stopped_run_goes_on(tmp_path, monkeypatch):
    calls = []

    def ask(source, out, model, arm, cases):
        calls.append(len(cases))
        if len(calls) == 2:
            raise SystemExit("stopped")
        return [dict(text=c["id"], right=True) for c in cases for _ in c["questions"]]

    monkeypatch.setattr(quiz, "ask", ask)
    run = lambda levels: quiz.answers(None, tmp_path, None, "arm", "main", levels, 1, 24)
    with pytest.raises(SystemExit):
        run({"swap": [1]})
    assert len(run({"swap": [1]})) == 24 and calls == [10, 10, 10, 4]
    with pytest.raises(ValueError):
        run({"swap": [2]})
