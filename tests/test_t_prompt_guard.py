"""The guard changes the order code alone, and only for graphs without Qwen4's two operations."""
import os
from pathlib import Path

import pytest

from validation.gguf import build_t_prompt_guard as guard

ROOT = os.environ.get("MP_TEST_METAL_SRC")
pytestmark = pytest.mark.skipif(not ROOT, reason="set MP_TEST_METAL_SRC to the pinned ggml-metal sources")


@pytest.mark.parametrize("mode", guard.MODES)
def test_only_the_order_changes(mode):
    raw = {f: (Path(ROOT) / f).read_text() for f in guard.HASHES}
    old, new = guard.fixed.patch_sources(dict(raw), mode), guard.patch_sources(dict(raw), mode)
    assert [f for f in new if new[f] != old[f]] == [guard.COMMON]
    text = new[guard.COMMON]
    assert text.count("known.yes();") == 2                      # both switches of the new order
    assert text.count("mp_touch = false;") == 2                 # declared off, and off again after ordering
    assert text.index("mp_touch = !known.hyper") < text.index("= ggml_metal_graph_optimize_reorder(nodes);") < text.rindex("mp_touch = false;")


def test_unknown_mode():
    with pytest.raises(ValueError):
        guard.patch_sources({}, "nothing")
