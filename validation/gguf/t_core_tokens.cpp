// t_core_tokens MODEL.gguf < TEXTS > TOKENS: the tokens of finished prompts, by llama.cpp's own tokenizer. Loads only the vocabulary.
// TEXTS: a line "name length", then so many bytes and a line end, again and again. TOKENS: a line "name id id ..." for each.
#include "llama.h"
#include <cstdio>
#include <iostream>
#include <string>
#include <vector>

int main(int, char ** argv) {
    llama_log_set([](ggml_log_level, const char *, void *) {}, nullptr);
    auto p = llama_model_default_params(); p.vocab_only = true;
    auto * m = llama_model_load_from_file(argv[1], p);
    if (!m) { fprintf(stderr, "cannot load the vocabulary\n"); return 1; }
    std::string name; size_t n;
    while (std::cin >> name >> n) {
        std::string text(n, 0); std::cin.get(); std::cin.read(text.data(), std::streamsize(n));
        std::vector<llama_token> ids(n + 16);
        const int count = llama_tokenize(llama_model_get_vocab(m), text.data(), int(n), ids.data(), int(ids.size()), true, true);
        if (count < 0) { fprintf(stderr, "%s: too many tokens\n", name.c_str()); return 1; }
        printf("%s", name.c_str()); for (int i = 0; i < count; ++i) printf(" %d", ids[size_t(i)]); printf("\n");
    }
}
