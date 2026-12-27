import os
from pathlib import Path

import pytest

from validation.gguf import build_t_expert_best as build


@pytest.mark.skipif("MP_TEST_METAL_SRC" not in os.environ, reason="needs the pinned Metal sources")
@pytest.mark.parametrize("mode", build.MODES)
def test_patches_apply_and_copies_follow_writes(mode):
    src = Path(os.environ["MP_TEST_METAL_SRC"])
    out = build.patch_sources({name: (src/name).read_text() for name in build.HASHES}, mode)
    obj = out[build.OBJC]
    # Six entry points write to a weight buffer. Each marks both kinds of stored data.
    assert obj.count("->mp_int8) mp_x8_written(") == 6
    assert obj.count("e->stale = true") == 3   # both lists, and a new scale table
    assert "recommendedMaxWorkingSetSize" in obj
    assert obj.count("@synchronized(mp_x8_lock())") == 3
    assert ("MPTRACE COPY" in obj) == mode.endswith("Audit")


def test_modes_are_opt_in():
    with pytest.raises(ValueError):
        build.patch_sources({}, "exactStack")
