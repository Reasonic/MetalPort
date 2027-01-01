// t_prompt_bits CORE_FOLDER MODEL.gguf TOKENS LENGTH ...: what a prompt leaves behind, as numbers to compare between two builds or two settings. Prints one line for each thing, with a hash of its bits:
//   scores and memory     the prompt read as users get it: the last token's scores, and every piece of the chat's memory (keys, values, states of all layers)
//   NAME LAYER            read again, with the values of all rows behind every part of every layer
// The prompts stand one behind the other in TOKENS. Two builds are equal if their lines are: diff a.txt b.txt. The ways in use go to stderr, as they may have other names.
#include "../../../metalport/gguf/core/model.h"
#include <cstdio>
#include <cstring>
#include <fstream>
#include <iterator>
#include <map>

using namespace core;
static uint64_t mixed(uint64_t h, const void * from, size_t bytes) {
    const char * p = static_cast<const char *>(from);
    for (uint64_t w; bytes; ) { const size_t n = std::min(bytes, sizeof w); w = 0; memcpy(&w, p, n); h = (h ^ w)*0x9E3779B97F4A7C15ull; h ^= h >> 29; p += n; bytes -= n; }
    return h;
}

int main(int argc, char ** argv) { @autoreleasepool {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    need(argc >= 5, "usage: t_prompt_bits CORE_FOLDER MODEL.gguf TOKENS LENGTH ...");
    std::ifstream f(argv[3]);
    const std::vector<int32_t> text((std::istream_iterator<int32_t>(f)), {});
    std::vector<int> lengths; size_t all = 0; int room = 0;
    for (int a = 4; a < argc; ++a) { lengths.push_back(atoi(argv[a])); need(lengths.back() > 0, "a length is a number of tokens"); all += size_t(lengths.back()); room = std::max(room, lengths.back()); }
    need(text.size() >= all, "the text is too short");
    Engine engine({argv[1]});
    auto model = open_model(engine, argv[2], room + ROWS, false);
    fprintf(stderr, "pieces of up to %d rows\n", model->most);
    const int32_t * prompt = text.data();
    for (const int length : lengths) { @autoreleasepool {
        {
            auto chat = model->chat();
            const float * s = model->read(*chat, prompt, length);
            printf("%d tokens, scores %016llx\n", length, mixed(1, s, size_t(model->vocabulary())*4));
            int i = 0;
            for (const auto & [p, n] : chat->memory()) printf("%d tokens, memory %d, %zu bytes %016llx\n", length, i++, n, mixed(1, p, n));
        }
        std::map<std::pair<std::string, int>, std::pair<uint64_t, size_t>> seen;
        auto chat = model->chat();
        int rows = 0;
        model->inside = true;
        model->watch = [&](const char * name, int layer, const float * v, int width) { auto & s = seen[{name, layer}]; const size_t n = size_t(rows)*size_t(width); s.first = mixed(s.first, v, n*4); s.second += n; };
        for (int at = 0; at < length; at += rows) { rows = std::min(model->most, length - at); need(rows == model->piece(rows, at), "this piece would be cut again"); model->read(*chat, prompt + at, rows); }
        model->watch = nullptr; model->inside = false;
        need(!seen.empty(), "no values behind the parts");
        for (const auto & [key, s] : seen) printf("%d tokens, %s %d, %zu values %016llx\n", length, key.first.c_str(), key.second, s.second, s.first);
        prompt += length;
    } }
    return 0;
} }
