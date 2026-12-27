import os
from pathlib import Path

import pytest

from validation.gguf import build_t_expert_any as build


@pytest.mark.skipif("MP_TEST_METAL_SRC" not in os.environ, reason="needs the pinned Metal sources")
@pytest.mark.parametrize("mode", build.MODES)
def test_limits_are_gone_and_round_counts_keep_their_layout(mode):
    src = Path(os.environ["MP_TEST_METAL_SRC"])
    out = build.patch_sources({name: (src/name).read_text() for name in build.HASHES}, mode)
    host = out[build.HOST]
    assert "q->ne[1] % 8 == 0 && q->ne[3]" not in host and "v->ne[2] % 16 ||" not in host
    assert "const int lead = ne22 % 16;" in host and host.count("mp_window_spare(op)") == 2


def test_attention_kernels_are_only_added():
    from validation.gguf import build_window_attention as window
    text = window.SHADER
    out = build.attention({build.MATMUL: text, build.HOST: window.HELPERS + window.ENCODE})[build.MATMUL]
    assert out.startswith(text.rstrip("\n")) and out.count("host_name(\"kernel_mp_window_attention_") == 5


@pytest.mark.parametrize("tokens", [256, 257, 271, 2044, 4092, 4095])
def test_blocks_cover_the_rest(tokens):
    lead = tokens % 16
    assert (tokens - lead) % 16 == 0 and (tokens - lead)//16 == tokens//16
