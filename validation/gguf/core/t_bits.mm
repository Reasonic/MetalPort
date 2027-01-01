// t_bits CORE_FOLDER MODEL.gguf TOKENS: a number for the bits of a model's scores, and of all that a chat keeps, in checks, rounds and pieces of a prompt. Two builds that should calculate the same print the same lines.
// TOKENS: a text's tokens as numbers, at least 4,000. CORE_ONLY and the like choose the ways. It proves nothing about a single build.
#include "../../../metalport/gguf/core/model.h"
#include <cstdio>
#include <fstream>
#include <iterator>

using namespace core;
static uint64_t sum(const void * v, size_t bytes, uint64_t h = 1469598103934665603u) { const auto * p = (const uint64_t *) v; for (size_t i = 0; i < bytes/8; ++i) h = (h ^ p[i])*1099511628211u; return h; }
int main(int argc, char ** argv) { @autoreleasepool {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    need(argc == 4, "usage: t_bits CORE_FOLDER MODEL.gguf TOKENS");
    std::ifstream f(argv[3]);
    const std::vector<int32_t> text((std::istream_iterator<int32_t>(f)), std::istream_iterator<int32_t>());
    need(text.size() >= 4000, "the text is too short");
    Engine engine({argv[1]});
    auto model = open_model(engine, argv[2], 4352, false);
    const size_t words = size_t(model->vocabulary())/2*2;
    const auto kept = [&](Chat & c) { uint64_t h = 1; for (const auto & [at, bytes] : c.memory()) h = sum(at, bytes, h); return h; };
    for (const int n : {1, 5, 16, 50, 300, 812, 2500, 3900}) { @autoreleasepool {
        auto chat = model->chat();
        const uint64_t prompt = sum(model->read(*chat, text.data(), n), words*4), then = kept(*chat);
        uint64_t round = 1;
        for (const int rows : {1, 3, 8}) round = sum(model->check({{chat.get(), text.data() + n, rows, true}}), size_t(rows)*words*4, round), chat->take_back(rows - 1);
        printf("bits: %4d tokens: scores %016llx, kept %016llx, checks behind it %016llx, kept %016llx\n", n, prompt, then, round, kept(*chat));
    } }
    return 0;
} }
