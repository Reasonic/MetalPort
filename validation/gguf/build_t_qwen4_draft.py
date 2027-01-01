"""What Qwen4 hands to a separate draft model (DFlash2).

Between its layers Qwen4 keeps four streams for a token. llama.cpp b13044 gives the draft model their plain average.
The draft model of Inco AI guesses better from the signal that the layer's attention reads: every stream brought to
the same scale, weighed by the layer's own gate, then averaged. The layer calculates it anyway. Only the guesses
change. The target model still checks each token, so its choices stay its own.
"""
from . import build_t_draft_words as words
from .build_moe import replace_once

GRAPH = "src/models/qwen4exp.cpp"
MEAN = """        if ((size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il]) {
            res->t_layer_inp[il] = hc_stream_mean(ctx0, res_hc);
            cb(res->t_layer_inp[il], "layer_inp", il);
            ggml_build_forward_expand(gf, res->t_layer_inp[il]);
        }

"""
MIXED = """        ggml_tensor * cur = attn_mix.cur;

        ggml_build_forward_expand(gf, cur);
"""


def graph(text):
    text = replace_once(text, MEAN, "")
    text = replace_once(text, MIXED, MIXED + """        // For a draft model: what this layer's attention reads. It guesses better from it than from the average of the streams.
        if ((size_t) il < cparams.embeddings_layer_inp.size() && cparams.embeddings_layer_inp[il]) res->t_layer_inp[il] = cur;
""")
    start = text.index("// DFlash drafters read the layer inputs")        # nobody else needs it, and an unused function warns
    return text[:start] + text[text.index("\n}\n", start) + 3:].lstrip("\n")


def sources():
    return {GRAPH: graph, **words.sources()}
