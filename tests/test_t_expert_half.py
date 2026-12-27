import os
from pathlib import Path

import numpy as np
import pytest

from validation.gguf import build_t_expert_half as build

VALUES = np.array([-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113])
TABLE = np.array([int(x[:-1]) for x in build.wide_table().split(",")], dtype=np.uint64)


def words(product_even, product_odd):
    even = (product_even + 0x00800080) & 0xffffffff
    odd = (product_odd + 0x00800080) & 0xffffffff
    return ((even >> 8) & 0x00ff00ff) | (odd & 0xff00ff00)


def test_iq4_pairs_round_and_pack():
    """Every byte and every step: the packed bytes are the scaled values, rounded, in the documented order."""
    code = np.arange(256)
    other = (code*37 + 11) % 256
    for m in range(-256, 257):
        d = m/256
        got = words(TABLE*(m & 0xffffffff), TABLE[other]*(m & 0xffffffff)).astype(np.uint32)
        bytes_ = got[:, None].view(np.uint8).reshape(-1, 4).view(np.int8)
        want = np.stack([VALUES[code & 15], VALUES[other & 15], VALUES[code >> 4], VALUES[other >> 4]], 1)*d
        assert np.abs(bytes_ - want).max() <= 0.5 + 1/128, m


def test_q4_codes_round_and_pack():
    rng = np.random.default_rng(1)
    for _ in range(4000):
        # Any gain and bias whose results fit in 127, as the row scale guarantees.
        low, high = np.sort(rng.uniform(-127, 127, 2))
        gain, bias = (high - low)/15, -low
        m, z = int(np.rint(256*gain)), (0x00800080 - int(np.rint(256*bias))*0x00010001) & 0xffffffff
        codes = rng.integers(0, 16, (8, 4))
        w = (codes*(1 << np.arange(0, 32, 8))).sum(1).astype(np.uint64)
        even = ((w & 0x000f000f)*m + z) & 0xffffffff
        odd = (((w >> 8) & 0x000f000f)*m + z) & 0xffffffff
        got = (((even >> 8) & 0x00ff00ff) | (odd & 0xff00ff00)).astype(np.uint32)
        assert np.abs(got[:, None].view(np.uint8).reshape(-1, 4).view(np.int8) - (gain*codes - bias)).max() <= 0.55


def test_input_order_matches_unpacked_weights():
    """Column list of one 32-group as the unpacking emits it, and as the rounding pass reads it."""
    unpacked = [8*lane + c for lane in range(2) for j in range(4) for c in (2*j, 2*j + 1, 2*j + 16, 2*j + 17)]
    read = []
    for k in range(8):
        at = k//8*16 + k % 8//4*4 + k % 4
        read += [2*at, 2*at + 1, 2*(at + 8), 2*(at + 8) + 1]
    assert read == unpacked and sorted(read) == list(range(32))


@pytest.mark.skipif("MP_TEST_METAL_SRC" not in os.environ, reason="needs the pinned Metal sources")
@pytest.mark.parametrize("mode", build.MODES)
def test_patches_apply(mode):
    src = Path(os.environ["MP_TEST_METAL_SRC"])
    raw = {name: (src/name).read_text() for name in build.HASHES}
    out = build.patch_sources(dict(raw), mode)
    assert out[build.MATMUL].count("kernel_mp_x8_expert<block_iq4_xs, true, false>") == 2
    assert out[build.OBJC].count("mp_x8_written(") == 7
    assert ("MPTRACE X8" in out[build.HOST]) == mode.endswith("Audit")
