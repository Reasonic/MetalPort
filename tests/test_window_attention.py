import os
import re
from pathlib import Path

import pytest

from validation.gguf import build_window_attention as build

SOURCE = os.environ.get("MP_TEST_METAL_SRC")


def test_modes_are_opt_in_and_separate():
    from validation.gguf import build_exact_stack as exact
    from validation.gguf import build_int8_prompt as int8

    assert not set(build.MODES) & {*exact.MODES, *int8.MODES}
    with pytest.raises(ValueError):
        build.patch_sources({}, "exactStack")


@pytest.mark.skipif(not SOURCE, reason="needs the b13044 Metal sources")
@pytest.mark.parametrize("mode", build.MODES)
def test_keeps_every_existing_kernel_and_path(mode):
    raw = {f: (Path(SOURCE) / f).read_text() for f in build.HASHES}
    module, base = build.BASES[mode.removesuffix("Audit")]
    before = {**raw, **module.patch_sources({f: raw[f] for f in module.HASHES}, base)}
    after = {**raw, **build.patch_sources(dict(raw), mode)}
    assert {f for f in after if after[f] != before[f]} == {build.HOST, build.MATMUL}
    assert after[build.MATMUL].startswith(before[build.MATMUL])
    host = after[build.HOST]
    # One early return in front of the untouched sparse path.
    assert host.count("mp_window_encode(ctx, op, bid_idx,") == 1
    assert ("MP_ATTN_WINDOW" in host) == mode.endswith("Audit")
    assert not re.search(r"@[A-Z]+@", host)


def row_list(selected, stride, tile=32, stale=0):
    """The list kernel's contract, on a buffer full of leftovers from other work."""
    out = [stale] * stride
    out[: len(selected)] = selected[:stride]
    end = min((len(selected) + tile - 1) // tile * tile + 1, stride)
    for i in range(len(selected), end):
        out[i] = -1
    return out


def read_tiles(out, tile=32):
    got = []
    for at in range(0, len(out), tile):
        if out[at] < 0:
            break
        got += [r for r in out[at : at + tile] if r >= 0]
    return got


@pytest.mark.parametrize("count", [0, 1, 31, 32, 33, 63, 64, 65, 95, 96, 127, 128])
def test_readers_stop_at_the_end_of_the_list(count):
    # Leftover zeros after a partly filled tile once counted cache row 0 again and again.
    chosen = list(range(5, 5 + count))
    assert read_tiles(row_list(chosen, 128)) == chosen
    assert "/MP_WINDOW_C*MP_WINDOW_C + 1, a.stride)" in build.SHADER
