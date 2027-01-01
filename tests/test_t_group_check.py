"""The check that no group of steps is cut by the end of a command buffer. With a build and a model it runs for real."""
import os

import pytest

from validation.gguf import group_check as check


def log(blocks, **kernels):
    return "\n".join([f"MPKERNELS graph 6740 steps {blocks} blocks", *(f"MPKERNEL {k} {n}" for k, n in kernels.items()), "another line"]) + "\n"


def test_compare():
    whole = check.graphs(log(1, eight=77, slim=130) + log(1, mix=80))
    assert whole == [(6740, 1, {"eight": 77, "slim": 130}), (6740, 1, {"mix": 80})]
    assert check.compare(check.graphs(log(21, eight=77, slim=130) + log(22, mix=79)), whole) == []            # the short first block
    cut = check.compare(check.graphs(log(21, eight=58, slim=149) + log(22, mix=80)), whole)                    # as in 12a9489
    assert len(cut) == 2 and cut[0].startswith("graph 0: eight 58 times, 77")
    assert check.compare([], whole) and check.compare(whole, whole) and check.compare(check.graphs(log(21, eight=77)), whole)


@pytest.mark.skipif(not os.environ.get("MP_GROUP_PROBE"), reason="needs MP_GROUP_PROBE (probe beside a build), MP_GROUP_GGUF, MP_GROUP_TEXT and the graphics chip")
def test_build():
    assert check.main(*(os.environ[f"MP_GROUP_{x}"] for x in ("PROBE", "GGUF", "TEXT"))) == 0
