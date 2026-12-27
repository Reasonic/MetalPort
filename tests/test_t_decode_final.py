"""The final candidates patch cleanly, and the exact one carries nothing that changes a score."""
import os
from pathlib import Path

import pytest

from validation.gguf import build_t_decode_final as final, build_t_decode_head as head

ROOT = os.environ.get("MP_TEST_METAL_SRC")
pytestmark = pytest.mark.skipif(not ROOT, reason="set MP_TEST_METAL_SRC to the pinned ggml-metal sources")
INEXACT = ("mp_head_encode", "kernel_mp_head", "kernel_mp_check", "mp_unit", "mp_window_attention", "X8")


@pytest.fixture(scope="module")
def raw():
    return {f: (Path(ROOT) / f).read_text() for f in final.HASHES}


@pytest.mark.parametrize("mode", final.MODES)
def test_every_mode_patches(raw, mode):
    assert final.patch_sources(raw, mode) != raw


@pytest.mark.parametrize("mode", ("finalExact", "finalExactChain"))
def test_exact_build_has_no_inexact_kernel(raw, mode):
    text = "\n".join(final.patch_sources(raw, mode).values())
    stock = "\n".join(raw.values())
    assert [w for w in INEXACT if w in text and w not in stock] == []


def test_head_is_limited_and_only_in_its_modes(raw):
    host = "\n".join(final.patch_sources(raw, "finalHead").values())
    assert "tokens >= 2 && tokens <= 8 && tokens == ctx->mp_verify_width" in host
    assert f"draft ? {head.MARGIN['draft']}f : {head.MARGIN['target']}f" in host and head.MARGIN["target"] == 12
    assert "mp_head_encode" not in "\n".join(final.patch_sources(raw, "finalTile").values())
