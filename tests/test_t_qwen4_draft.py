"""What Qwen4 hands to a draft model, and the converter's 8-bit option. No model and no GPU."""
import os
from pathlib import Path

import pytest

from validation.gguf import build_t_qwen4_draft as qwen4
from validation.gguf.t_draft_convert import LAYER, TOP, large

SOURCE = os.environ.get("MP_TEST_METAL_SRC")


@pytest.mark.skipif(not SOURCE, reason="needs the pinned sources")
def test_the_draft_reads_what_the_attention_reads():
    text = (Path(SOURCE).parents[2] / qwen4.GRAPH).read_text()
    new = qwen4.graph(text)
    assert "hc_stream_mean" in text and "hc_stream_mean" not in new
    assert new.count("res->t_layer_inp[il] = cur;") == 1
    # The signal is taken after the streams are merged and before the attention changes `cur`.
    assert new.index("hc_mix attn_mix = build_hc_mix(res_hc,") < new.index("res->t_layer_inp[il] = cur;") < new.index("cur = build_layer_attn_linear(inp->get_recr(), cur, il);")
    # Nothing else changes: the target's own calculation is the same text.
    cut = qwen4.MEAN, text[text.index("// DFlash drafters read"):text.index("\n}\n", text.index("static ggml_tensor * hc_stream_mean(")) + 3]
    left = text
    for part in cut:
        left = left.replace(part, "")
    same = [line for line in new.splitlines() if "t_layer_inp" not in line and "For a draft model" not in line and line.strip()]
    assert same == [line for line in left.splitlines() if line.strip()]


def test_only_the_large_matrices_get_eight_bits():
    names = ["blk.0." + name for name in LAYER.values()] + list(TOP.values())
    assert sorted(name for name in names if large(name)) == sorted(
        ["fc.weight"] + [f"blk.0.{name}.weight" for name in ("ffn_up", "ffn_down", "ffn_gate", "attn_q", "attn_k", "attn_v", "attn_output")])
