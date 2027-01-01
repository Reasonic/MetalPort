// t_rounds CORE_FOLDER MODEL.gguf TOKENS [CHATS]: rounds without a draft against check after check, for a model that keeps states (Qwen4) or not.
// Several chats with prompts and answers of different lengths write together, one row each. Then each gets more of a prompt, and they write again, in another order. Every token has to be the one
// that a check alone gives for a chat that was never in a round. TOKENS: a file of t_core_values (.tokens)
#include "../../../metalport/gguf/core/writer.h"
#include <cstdio>
#include <fstream>

using namespace core;
static std::vector<int32_t> whole(const std::string & path) {
    std::ifstream f(path, std::ios::binary | std::ios::ate);
    need(bool(f), "the file of tokens is missing");
    std::vector<int32_t> v(size_t(f.tellg())/4);
    f.seekg(0); f.read((char *) v.data(), std::streamsize(v.size()*4));
    return v;
}
struct Plan { int prompt, answer, more, answer2; };

int main(int argc, char ** argv) { @autoreleasepool {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    need(argc >= 4, "usage: t_rounds CORE_FOLDER MODEL.gguf TOKENS [CHATS]");
    Engine engine({argv[1]});
    const auto file = whole(argv[3]);
    const int32_t * text = file.data() + 2 + file[1];
    auto model = open_model(engine, argv[2], 1024, getenv("CORE_EXACT"));
    model->list();
    Writer writer(engine, *model);
    const int words = model->vocabulary();
    const std::vector<Plan> all = {{20, 5, 3, 9}, {37, 18, 7, 4}, {3, 11, 1, 12}, {50, 6, 16, 7}, {18, 1, 2, 3}, {7, 16, 5, 1}, {33, 2, 18, 8}, {16, 13, 4, 5}};
    const size_t n = argc > 4 ? size_t(atoi(argv[4])) : 3;
    need(n && n <= all.size() && n <= size_t(CHATS), "number of chats");
    const Wish best = wish(words, 0, 0, 1, 0, 1, {});

    // Alone: every token is chosen on the processor
    std::vector<std::vector<int>> should(n);
    for (size_t i = 0; i < n; ++i) {
        auto chat = model->chat();
        const int32_t * at = text + i*97;
        const auto answer = [&](const float * s, int count) {
            for (int k = 0;; ++k) {
                const int32_t token = choose(s, best, 0);
                need(token >= 0, "scores are no numbers");
                should[i].push_back(token);
                if (k == count) return;             // the last one isn't stored yet
                s = model->check({{chat.get(), &token, 1, true}});
            }
        };
        answer(model->read(*chat, at, all[i].prompt), all[i].answer);
        std::vector<int32_t> more{should[i].back()};
        more.insert(more.end(), at + 200, at + 200 + all[i].more);
        answer(model->read(*chat, more.data(), int(more.size())), all[i].answer2);
    }

    // Together
    std::vector<std::vector<int>> is(n);
    std::vector<std::unique_ptr<Chat>> chats;
    int rounds = 0;
    const auto write = [&](bool second) {
        std::vector<Writer::Start> starts;
        std::vector<size_t> who;
        for (size_t k = 0; k < n; ++k) {
            const size_t i = second ? n - 1 - k : k;
            who.push_back(i);
            starts.push_back({chats[i].get(), best, second ? all[i].answer2 : all[i].answer, uint32_t(is[i].back())});
        }
        writer.begin(starts, 1);
        std::vector<bool> over(n);
        while (writer.send()) {}
        while (const Record * r = writer.next()) {
            while (writer.send()) {}
            ++rounds;
            for (size_t k = 0; k < n; ++k) if (!over[k]) { is[who[k]].insert(is[who[k]].end(), r[k].tokens, r[k].tokens + r[k].kept); over[k] = r[k].done; if (r[k].done == ROUND_FAULT) printf("chat %zu: a score was no number\n", who[k]); }
        }
    };
    for (size_t i = 0; i < n; ++i) { chats.push_back(writer.chat()); is[i].push_back(choose(writer.read(*chats[i], text + i*97, all[i].prompt), best, 0)); }
    write(false);
    for (size_t i = 0; i < n; ++i) {
        std::vector<int32_t> more{is[i].back()};
        more.insert(more.end(), text + i*97 + 200, text + i*97 + 200 + all[i].more);
        is[i].push_back(choose(writer.read(*chats[i], more.data(), int(more.size())), best, 0));
    }
    write(true);
    int wrong = 0;
    for (size_t i = 0; i < n; ++i) {
        size_t same = 0;
        while (same < is[i].size() && same < should[i].size() && is[i][same] == should[i][same]) ++same;
        const bool good = same == should[i].size() && is[i].size() == same;
        wrong += !good;
        printf("chat %zu: %zu tokens, %s%s\n", i, should[i].size(), good ? "all as alone" : "DIFFERENT from number ", good ? "" : std::to_string(same).c_str());
    }
    printf("%d rounds, %zu chats together: %s\n", rounds, n, wrong ? "WRONG" : "good");
    return wrong ? 1 : 0;
} }
