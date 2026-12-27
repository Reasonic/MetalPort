from validation.gguf.t_draft_report import summary, walk
from validation.gguf.t_draft_convert import rename


def test_walk_counts_and_never_reads_past_the_end():
    tokens = [1, 2, 3, 4, 5, 6]
    good = [tokens[i + 1:] + [9] * 7 for i in range(5)]
    assert walk(good, tokens, 3) == [(3, 3), (0, 0)]
    assert walk([[9] * 7] * 5, tokens, 3) == [(0, 3), (0, 3), (0, 2), (0, 1), (0, 0)]
    assert summary(good, tokens, 3)["tokens_per_step"] == 2.5


def test_names():
    assert rename("layers.3.mlp_conv.kernel_projection.weight") == "blk.3.ffn_conv_proj.weight"
    assert rename("hidden_norm.weight") == "enc.output_norm.weight"
