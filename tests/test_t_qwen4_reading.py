"""Exact mode's prompt kernels for Qwen4 in fast mode. No model and no GPU."""
import os
from pathlib import Path

import pytest

from validation.gguf import build_modes, build_t_muse_halves as halves, build_t_qwen4_read as read
from validation.gguf.build_prefill import HOST

SOURCE = os.environ.get("MP_TEST_METAL_SRC")


@pytest.mark.skipif(not SOURCE, reason="needs the pinned Metal sources")
def test_exact_kernels_have_a_switch_and_only_without_a_matrix_unit():
    names = {**build_modes.hashes("exactAllRelease"), **build_modes.hashes("fastTileChain"), **halves.HASHES}
    raw = {name: (Path(SOURCE) / name).read_text() for name in names}
    fast, plain, exact = [build_modes.patch_sources(raw, mode, pieces=on)[HOST] for mode, on in (("fastTileChain", True), ("fastTileChain", False), ("exactAllRelease", True))]
    for name in read.SWITCHES:
        assert fast.count(f'mp_read_part(ctx, "{name}")') == 1
    assert "return !ggml_metal_device_get_props(ctx->dev)->has_tensor && " in fast
    assert "mp_read_part" not in plain + exact      # exact mode and builds without pieces stay as they were
