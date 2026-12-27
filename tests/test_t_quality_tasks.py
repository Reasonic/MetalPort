import pytest
from validation.gguf.t_quality_tasks import KINDS, score, suite


@pytest.mark.parametrize("kind", KINDS)
def test_scoring(kind):
    a, b = suite(kind, 1, 0, 3), suite(kind, 1, 2, 1)
    assert a[2] == b[0]
    for c in a:
        ans = c["answer"]
        if kind == "recall":
            good = "1: XXX0000 maybe\n" + "\n".join(f"{q + 1}: {code}" for q, (_, code) in enumerate(ans))
            assert score(kind, ans, good) == [True] * 10
            assert sum(score(kind, ans, good.replace(ans[3][1], "ZZZ0000"))) == 9
            assert sorted(d for d, _ in ans) == list(range(10))
        elif kind in ("copy", "strict"):
            tag = "copy" if kind == "copy" else "out"
            assert score(kind, ans, f"I will write <{tag}>\nx\n</{tag}><{tag}>\n{ans}\n</{tag}>") == [True]
            assert score(kind, ans, f"<{tag}>\n{ans} \n</{tag}>") == [False]
        else:
            assert score(kind, ans, f"ANSWER: 5 no\nANSWER: {ans}") == [True]
            assert score(kind, ans, f"ANSWER: {ans}1") == [False]
        assert score(kind, ans, "") == [False] * (10 if kind == "recall" else 1)
