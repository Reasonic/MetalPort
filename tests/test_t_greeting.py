"""The first markup of an answer, checked together with the prompt."""
from pathlib import Path

from metalport.gguf import engine

CPP = Path(engine.__file__).with_name("engine.cpp").read_text()


def test_expected_markup_never_decides():
    """The model chooses every token itself. Guesses come from earlier answers, only in fast mode, and wrong ones are removed."""
    start = CPP.index("if (const auto seen=greetings.find(known);")
    rule = CPP[start:CPP.index("{", start)]
    assert '!std::strcmp(greet,"0")' in rule and "MP_GREET" in engine.SWITCHES
    assert all(part in rule for part in ("rounded", "!hybrid", "!audit", "!cap", "!target.greedy"))
    begin = CPP[CPP.index("const auto begin = [&] {"):CPP.index("if (head) plugin->scored = begin;")]
    assert "id==target.ahead[greeted]" in begin and "id = target.choose(row + ++greeted,size);" in begin
    assert "if (greeted<guesses) target.trim(n+greeted);" in begin


def test_the_users_last_word_does_not_matter():
    """Muse's format ends a question with <|eot|><|start|>assistant. One token more would belong to the question."""
    assert "constexpr int GREETING_KEY = 3, " in CPP
