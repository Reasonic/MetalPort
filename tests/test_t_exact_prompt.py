"""The exact prompt kernels stack on every exact base and touch only the two files they name."""
import os
from pathlib import Path

import pytest

from validation.gguf import build_t_decode_final as final, build_t_decode_release as release, build_t_exact_prompt as exact
from validation.gguf.build_prefill import HOST
from validation.gguf.build_prefill_v2 import MATMUL

ROOT = os.environ.get("MP_TEST_METAL_SRC")
pytestmark = pytest.mark.skipif(not ROOT, reason="set MP_TEST_METAL_SRC to the pinned ggml-metal sources")
NAMES = {"attention": "kernel_mp_exact_attention", "delta": "kernel_mp_exact_delta", "index": "kernel_mp_exact_index"}


@pytest.fixture(scope="module")
def raw():
    return {f: (Path(ROOT) / f).read_text() for f in exact.HASHES}


@pytest.mark.parametrize("base", ((final, "finalExact"), (final, "finalExactChain"), (release, "finalExactChain")))
@pytest.mark.parametrize("parts", [(p,) for p in NAMES] + [tuple(NAMES)])
def test_parts_stand_alone(raw, base, parts):
    before = base[0].patch_sources(raw, base[1])
    after = exact.apply(before, parts)
    assert {f for f in before if before[f] != after[f]} == {HOST, MATMUL}
    assert after[MATMUL].startswith(before[MATMUL])   # kernels are only added
    for part, name in NAMES.items():
        assert (f'"{name}"' in after[HOST]) == (part in parts) == (f"kernel void {name}(" in after[MATMUL])
    assert "MPTRACE EXACT" not in after[HOST]


def test_modes(raw):
    for mode in exact.MODES:
        host = exact.patch_sources(raw, mode)[HOST]
        assert ("MPTRACE EXACT" in host) == mode.endswith("Audit")
