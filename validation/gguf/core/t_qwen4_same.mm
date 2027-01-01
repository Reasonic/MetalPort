// t_qwen4_same CORE_FOLDER MODEL.gguf REFERENCE: a token's scores have to be the same bits for every number of rows from 1 to 16.
// REFERENCE.tokens as t_core has it: the prompt's length, the widths, the text. Two comparisons with the checks of 1 row:
//   from one place    checks of 1 to 16 rows from four neighbouring places on, which are not counted
//   along the text    a chat of its own for 2, 3, 4, 5, 8 and 16 rows, which goes along 48 tokens, so that what it stores differs as well
// A reference with more than 2,048 tokens is also tested from token 2,036 on: there the 48 tokens cross the place where attention begins to choose its groups of 4, and every row has its own share of them.
// CORE_ONLY picks the ways, so that one part alone can be tested beside the plain ways of the others
#include "../../../metalport/gguf/core/model.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iterator>

using namespace core;
int main(int argc, char ** argv) { @autoreleasepool {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    need(argc == 4, "usage: t_qwen4_same CORE_FOLDER MODEL.gguf REFERENCE");
    std::ifstream f(std::string(argv[3]) + ".tokens", std::ios::binary);
    const std::vector<char> bytes((std::istreambuf_iterator<char>(f)), {});
    std::vector<int32_t> tokens(bytes.size()/4);
    memcpy(tokens.data(), bytes.data(), tokens.size()*4);
    need(tokens.size() > 2, "no tokens");
    std::vector<int> prompts = {tokens[0]};
    if (tokens[0] > 2048) prompts.insert(prompts.begin(), 2036);
    const int32_t * text = tokens.data() + 2 + tokens[1];
    constexpr int LENGTH = 48, PLACES = 4;
    need(tokens.size() >= size_t(2 + tokens[1] + tokens[0] + LENGTH), "the text is too short");
    Engine engine({argv[1]});
    auto model = open_model(engine, argv[2], tokens[0] + 256, getenv("CORE_EXACT"));
    model->list();
    const size_t words = size_t(model->vocabulary());
    bool good = true;
    for (const int prompt : prompts) { @autoreleasepool {
    struct Kept { int place; std::vector<float> scores; };
    std::vector<std::vector<Kept>> all(ROWS + 1);           // by number of rows
    const auto chat = model->chat();
    model->read(*chat, text, prompt);
    std::vector<float> one(size_t(LENGTH)*words);
    for (int at = 0; at < LENGTH; ++at) {
        if (at < PLACES) for (int rows = 1; rows <= ROWS; ++rows) { const float * s = model->repeat({{chat.get(), text + prompt + at, rows, true}}); all[size_t(rows)].push_back({at, {s, s + size_t(rows)*words}}); }
        const float * s = model->check({{chat.get(), text + prompt + at, 1, true}});
        std::copy(s, s + words, one.data() + size_t(at)*words);
    }
    const auto compare = [&](const char * what, int rows, int place, const float * s, int count, int & equal, double & most) {
        for (int r = 0; r < count; ++r) {
            const float * a = s + size_t(r)*words, * b = one.data() + size_t(place + r)*words;
            if (!memcmp(a, b, words*4)) { ++equal; continue; }
            double off = 0;
            for (size_t w = 0; w < words; ++w) { need(std::isfinite(a[w]) && std::isfinite(b[w]), "a score is no number"); off = std::max(off, std::abs(double(a[w]) - b[w])); }
            if (most == 0) printf("  %s, %d rows: place %d, row %d is the first with other bits, by %.2e\n", what, rows, prompt + place + r, r, off);
            most = std::max(most, off); good = false;
        }
    };
    printf("behind %d tokens\n", prompt);
    for (int rows = 1; rows <= ROWS; ++rows) {
        int equal = 0, count = 0; double most = 0;
        for (const auto & k : all[size_t(rows)]) { compare("from one place", rows, k.place, k.scores.data(), rows, equal, most); count += rows; }
        printf("  from one place, %2d rows: same bits %d of %d, largest difference of a score %.2e\n", rows, equal, count, most);
    }
    for (const int rows : {2, 3, 4, 5, 8, 16}) { @autoreleasepool {
        const auto own = model->chat();
        model->read(*own, text, prompt);
        int equal = 0, count = 0; double most = 0;
        for (int at = 0; at < LENGTH; at += rows) { const int n = std::min(rows, LENGTH - at); compare("along the text", rows, at, model->check({{own.get(), text + prompt + at, n, true}}), n, equal, most); count += n; }
        printf("  along the text, %2d rows: same bits %d of %d, largest difference of a score %.2e\n", rows, equal, count, most);
    } }
    } }
    printf("%s\n", good ? "good" : "NOT GOOD");
    return !good;
} }
