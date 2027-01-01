"""Lets a DFlash2 draft guess from the first part of the vocabulary only. For fast mode built with --pieces. The target still checks every guess.

The draft multiplies the whole output matrix of its target in every pass: 248,320 tokens for Qwen4, a third of the pass on an M4 Max. Vocabularies are
built from common to rare, so in many texts nearly all tokens stand in the first part. On eight recorded answers in English, German and code the
first 98,304 tokens of Qwen4 lost no step (635 instead of 636). Other languages can use the rest, so the plugin watches the text and
asks for the whole matrix again (metalport/gguf/dflash2.h).

  mp_draft_words(n)   The next passes of DFlash2 drafts see the first n tokens only. 0 is all of them. One thread, for every context.
"""
from metalport.gguf.build_moe import replace_once

DRAFT = "src/models/dflash.cpp"
STATE = """
// MetalPort: how much of the vocabulary a DFlash2 draft sees. See validation/gguf/build_t_draft_words.py
static int32_t mp_words = 0;
extern "C" LLAMA_API void mp_draft_words(int32_t n) { mp_words = n; }

// A kept graph fits only the number of words it was built for.
struct mp_words_input : public llm_graph_input_i {
    const int32_t built = mp_words;
    void set_input(const llama_ubatch *) override {}
    bool can_reuse(const llm_graph_params &) override { return built == mp_words; }
};

"""
HEAD = """    auto * output = get_lm_head(*this, model);
    cur = build_lora_mm(output, cur);
"""


def draft(text):
    mark = "ggml_tensor * llama_model_dflash::graph_base::build_logits(ggml_tensor * cur) {\n"
    text = replace_once(text, mark, STATE.lstrip("\n") + mark)
    return replace_once(text, HEAD, """    auto * output = get_lm_head(*this, model);
    if (model.dflash_selector_hidden && !model.d2t) {
        res->add_input(std::make_unique<mp_words_input>());
        // Q4_K may be stored without repeated scales (build_t_compact), and those kernels refuse a view.
        if (mp_words > 0 && mp_words < output->ne[1] && output->type != GGML_TYPE_Q4_K) output = ggml_view_2d(ctx0, output, output->ne[0], mp_words, output->nb[1], 0);
    }
    cur = build_lora_mm(output, cur);
""")


def sources():
    return {DRAFT: draft}
