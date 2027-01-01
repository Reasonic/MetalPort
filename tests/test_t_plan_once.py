"""llama.cpp plans the memory of its graphs again after every llama_set_embeddings_layer_inp, also when nothing changes: about 40 ms for Qwen4 on an M5, inside the next prompt.
The engine counts these plans. A tiny model on the processor shows that a second question of the same kind needs none."""
from test_gguf_dflash2 import IDS, Worker, needs_libs, tiny  # noqa: F401 (tiny is a fixture)


def ask(w, *modes):
    """The answers, and how many plans each question needed."""
    out = [w(IDS[:n], 12, mode) for n, mode in zip((40, 50, 60, 70, 80, 90), modes)]
    assert all((s["graph_plan_ms"] > 0) == (s["graph_plans"] > 0) for *_, s in out)
    return [r[:2] for r in out], [r[2]["graph_plans"] for r in out]


@needs_libs
def test_a_second_question_plans_nothing(tiny):  # noqa: F811
    with Worker(tiny) as w:
        now, plans = ask(w, *["mtp"] * 4)
    with Worker(tiny, MP_PLAN_AGAIN=1) as w:
        before, again = ask(w, *["mtp"] * 4)
    assert plans[1:] == [0, 0, 0] and all(again)         # the counter sees what the fix avoids
    assert now == before                                 # tokens and the digest of all scores


@needs_libs
def test_only_a_change_between_drafting_and_direct_plans(tiny):  # noqa: F811
    with Worker(tiny) as w:
        _, plans = ask(w, "mtp", "mtp", "direct", "direct", "mtp", "mtp")
    assert [bool(p) for p in plans[1:]] == [False, True, False, True, False]


@needs_libs
def test_graphs_without_a_draft_plan_nothing_later(tiny):  # noqa: F811
    with Worker(tiny) as w:
        _, plans = ask(w, *["direct"] * 4)
    assert plans[1:] == [0, 0, 0]
