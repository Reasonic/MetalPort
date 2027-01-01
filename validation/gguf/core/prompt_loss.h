// What t_prompt_loss (our engine) and t_prompt_loss_stock (llama.cpp) have in common: the accuracy of a prompt that is read in long pieces, seen in what follows it.
// Each text is cut into stretches. A stretch is a chat of its own: a prompt of 300 or 3,000 tokens, read as the program would read it, and then the tokens behind it in checks of 8 rows, whose losses count.
// MANY=n: only prompts of 300 tokens, up to n of a text, to look closer at one language or kind of text.
// Losses go to OUT/300/<text>.<who>.loss and OUT/3000/..., one a line, the text's tokens to OUT/<text>.ids.
#pragma once
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <string>
#include <vector>

namespace prompt_loss {
struct Kind { const char * name; int prompt, behind, most; };                   // most: stretches of a text
constexpr Kind KINDS[] = {{"300", 300, 250, 12}, {"3000", 3000, 500, 3}};
constexpr int ROWS_BEHIND = 8;
inline double loss(const float * s, int words, int token) {
    const double top = *std::max_element(s, s + words);
    double sum = 0;
    for (int i = 0; i < words; ++i) sum += std::exp(double(s[i]) - top);
    return std::log(sum) - (double(s[token]) - top);
}
inline std::string name_of(const std::string & path) { const size_t a = path.find_last_of('/') + 1; return path.substr(a, path.find_last_of('.') - a); }
// read(ids, n): a new chat with this prompt. check(ids, n): the scores of these n tokens behind it, [n][words]
template<class Read, class Check> void run(const std::string & out, const std::string & text, const char * who, const std::vector<int> & ids, int words, Read read, Check check) {
    const int many = getenv("MANY") ? atoi(getenv("MANY")) : 0;
    for (const auto & k : KINDS) {
        if (many && &k != KINDS) continue;
        const int step = k.prompt + k.behind, all = std::min(many ? many : k.most, (int(ids.size()) - 1)/step);
        if (all < 2) { fprintf(stderr, "%s is too short for prompts of %s tokens\n", text.c_str(), k.name); exit(1); }
        FILE * f = fopen((out + "/" + k.name + "/" + text + "." + who + ".loss").c_str(), "w");
        if (!f) { fprintf(stderr, "can't write to %s\n", out.c_str()); exit(1); }
        double sum = 0;
        for (int i = 0; i < all; ++i) {
            const int * at = ids.data() + i*step;
            read(at, k.prompt);
            for (int from = k.prompt; from < step; from += ROWS_BEHIND) {
                const int n = std::min(ROWS_BEHIND, step - from);
                const float * s = check(at + from, n);
                for (int r = 0; r < n; ++r) { const double l = loss(s + size_t(r)*size_t(words), words, at[from + r + 1]); sum += l; fprintf(f, "%.6f\n", l); }
            }
        }
        fclose(f);
        printf("%s, %s tokens in front: %d chats, perplexity %.3f\n", text.c_str(), k.name, all, std::exp(sum/all/k.behind));
    }
}
}
