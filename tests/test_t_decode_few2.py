"""build_t_decode_few2 against its parent: only the round, the row limit and the scratch size differ."""
import os
from pathlib import Path

import pytest

from validation.gguf import build_t_decode_few as few
from validation.gguf import build_t_decode_few2 as few2

SRC = Path(os.environ.get("MP_TEST_METAL_SRC", ""))
pytestmark = pytest.mark.skipif(not (SRC / "ggml-metal-ops.cpp").exists(), reason="set MP_TEST_METAL_SRC")


@pytest.mark.parametrize("mode", few2.MODES)
def test_changes(mode):
    raw = {name: (SRC / name).read_text() for name in few2.HASHES}
    before, after = few.patch_sources(raw, mode), few2.patch_sources(raw, mode)
    assert {k for k in after if after[k] != before[k]} == {few2.TENSOR, few2.HOST}
    changed = [(x, y) for x, y in zip(before[few2.HOST].splitlines(), after[few2.HOST].splitlines()) if x != y]
    assert len(changed) == 3 and len(before[few2.HOST].splitlines()) == len(after[few2.HOST].splitlines())


def test_every_block_is_unpacked_once():
    """Lane me writes blocks (me/4)*16 + 4j + me%4 of an 8 x 256 tile, read from input 64j + 16(me%4) of row me/4."""
    seen = {}
    for me in range(32):
        for j in range(4):
            slot, row, start = (me//4)*16 + 4*j + me % 4, me//4, 16*(4*j + me % 4)
            assert slot*16 == row*256 + start
            seen[slot] = seen.get(slot, 0) + 1
    assert seen == dict.fromkeys(range(8*256//16), 1)


def test_few3_only_lowers_the_row_limit():
    from validation.gguf import build_t_decode_few3 as few3
    raw = {name: (SRC / name).read_text() for name in few2.HASHES}
    for mode in few3.MODES:
        before, after = few2.patch_sources(raw, mode), few3.patch_sources(raw, mode)
        assert after[few2.HOST] == before[few2.HOST].replace("x->ne[1] > 1023", "x->ne[1] > 640") != before[few2.HOST]
        assert {k for k in after if after[k] != before[k]} == {few2.HOST}
