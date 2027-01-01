"""Guesses from repeated text. Needs a C++ compiler, no model and no GPU."""
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
CXX = shutil.which("clang++") or shutil.which("g++")
MAIN = r"""
#include "repeated_text.h"
#include <cstdio>
#include <cstdlib>
#include <cstring>
// Arguments: limit, tokens kept by each check so far (0: none), then the history.
int main(int c, char ** v) {
    RepeatedText r;
    if (std::getenv("OFF")) r.on = false;
    if (const char * tokens = std::getenv("PROMPT")) r.prompt = std::atoi(tokens);
    std::vector<int> history;
    for (int i=3; i<c; ++i) history.push_back(std::atoi(v[i]));
    if (std::atoi(v[2])) r.learn(std::atoi(v[2]));
    const int limit = std::atoi(v[1]), first = std::getenv("FIRST") ? std::atoi(std::getenv("FIRST")) : limit;
    for (int x : r.propose(history,limit,first,[](int x) { return x<0; })) std::printf("%d ",x);
    if (const char * kept = std::getenv("KEPT")) {
        r.learn(std::atoi(kept));
        std::printf("| %d %d %d |",r.copies,r.guesses,r.kept);
        for (int x : r.propose(history,limit,first,[](int x) { return x<0; })) std::printf(" %d",x);
    }
}
"""


@pytest.fixture(scope="module")
def tool(tmp_path_factory):
    if not CXX:
        pytest.skip("needs a C++ compiler")
    folder = tmp_path_factory.mktemp("repeated")
    (folder / "main.cpp").write_text(MAIN)
    subprocess.run([CXX, "-std=c++17", "-fsanitize=address,undefined", "-Wall", "-Werror", "-I", ROOT / "metalport/gguf", folder / "main.cpp", "-o", folder / "tool"], check=True)

    def run(history, limit=15, before=16, **env):
        return subprocess.run([folder / "tool", *map(str, (limit, before, *history))], env=env, capture_output=True, text=True, check=True).stdout.strip()
    return run


def numbers(text):
    return [int(x) for x in text.split()]


PAGE = list(range(100, 200))


def test_the_tokens_after_the_same_text_are_the_guesses(tool):
    assert numbers(tool([1, 2, *PAGE, 3, 4, *PAGE[:40]])) == PAGE[40:55]
    assert numbers(tool([1, 2, *PAGE, 3, 4, *PAGE[:40]], limit=7)) == PAGE[40:47]


def test_a_short_match_is_not_enough(tool):
    assert tool([*PAGE, 3, *PAGE[:27]]) == ""
    assert numbers(tool([*PAGE, 3, *PAGE[:28]])) == PAGE[28:43]


def test_the_longest_match_wins_and_then_the_newest(tool):
    one, two = [*PAGE[10:45], *range(500, 520)], [*PAGE[:45], *range(600, 620)]
    assert numbers(tool([*two, 7, *one, 8, *PAGE[:45]]))[0] == 600
    assert numbers(tool([*one, 7, *two, 8, *PAGE[:45]]))[0] == 600
    same = [*PAGE[:45]]
    assert numbers(tool([9, *same, *range(500, 520), 9, *same, *range(600, 620), 8, *same]))[0] == 600


def test_only_after_a_check_that_kept_much(tool):
    history = [*PAGE, 3, *PAGE[:40]]
    assert tool(history, before=0) == "" and tool(history, before=7) == ""
    assert numbers(tool(history, before=8)) == PAGE[40:55]


def test_a_wrong_copy_ends_it(tool):
    history = [*PAGE, 3, *PAGE[:40]]
    first, count, second = tool(history, KEPT="16").split("|")
    assert count.split() == ["1", "15", "15"] and numbers(second) == numbers(first)
    first, count, second = tool(history, KEPT="3").split("|")
    assert count.split() == ["1", "15", "2"] and second.strip() == ""


def test_the_first_copy_is_short_where_few_rows_are_cheaper(tool):
    history = [*PAGE, 3, *PAGE[:40]]
    first, _, second = tool(history, FIRST="7", KEPT="8").split("|")
    assert numbers(first) == PAGE[40:47] and numbers(second) == PAGE[40:55]
    # Half right: go on, but short again.
    first, _, second = tool(history, FIRST="7", KEPT="6").split("|")
    assert numbers(second) == PAGE[40:47]


def test_the_end_of_the_text_and_repeats_of_itself(tool):
    # A single repeated token matches itself one place earlier: only one guess would be left, so none is made.
    assert tool([5]*60) == ""
    # The same 20 tokens again and again: the guesses may run into the part that was just written.
    loop = list(range(20))*5
    assert numbers(tool(loop)) == list(range(15))
    assert tool([1]) == "" and tool([], before=16) == ""


def test_a_copy_ends_before_a_control_token(tool):
    # Negative numbers are control tokens here. With fewer than 7 tokens before one the draft does it.
    assert numbers(tool([*PAGE[:50], -1, *PAGE[50:], 3, *PAGE[:40]])) == PAGE[40:50]
    assert numbers(tool([*PAGE[:47], -1, *PAGE[50:], 3, *PAGE[:40]])) == PAGE[40:47]
    assert tool([*PAGE[:46], -1, *PAGE[50:], 3, *PAGE[:40]]) == ""


def test_only_the_prompt_is_copied(tool):
    history = [*PAGE, 3, *PAGE[:40]]
    assert numbers(tool(history, PROMPT="101")) == PAGE[40:55]
    assert numbers(tool(history, PROMPT="50")) == PAGE[40:50]
    assert tool(history, PROMPT="46") == "" and tool(history, PROMPT="2") == ""


def test_off(tool):
    assert tool([*PAGE, 3, *PAGE[:40]], OFF="1") == ""
