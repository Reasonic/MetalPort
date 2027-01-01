"""The draft without the end of the vocabulary: the change of llama.cpp's source. No model and no GPU. The rule itself is in test_draft_depth."""
import os
from pathlib import Path

import pytest

from validation.gguf import build_t_draft_words as words, build_t_qwen4_draft as qwen4

SOURCE = os.environ.get("MP_TEST_METAL_SRC")


@pytest.mark.skipif(not SOURCE, reason="needs the pinned sources")
def test_the_draft_can_leave_out_the_end_of_the_vocabulary():
    old = (Path(SOURCE).parents[2] / words.DRAFT).read_text()
    new = words.draft(old)
    head = new[new.index("::build_logits(ggml_tensor * cur) {"):]
    assert head.index("mp_words_input>()") < head.index("ggml_view_2d(ctx0, output") < head.index("build_lora_mm(output, cur)")
    assert new.index("struct mp_words_input") < new.index("::build_logits(ggml_tensor * cur) {")
    left = iter(new.splitlines())
    assert all(line in left for line in old.splitlines())          # every old line is still there, in order
    assert qwen4.sources()[words.DRAFT] is words.draft
