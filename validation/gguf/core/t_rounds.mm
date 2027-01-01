// t_rounds CORE_FOLDER MODEL.gguf TOKENS [CHATS]: rounds without a draft against check after check, for a model that keeps states (Qwen4) or not.
// Several chats with prompts and answers of different lengths write together. Then each gets more of a prompt, and they write again, in another order. Every token has to be the one
// that a check alone gives for a chat that was never in a round. TOKENS: a file of t_core_values (.tokens)
// First with one row each. Then with guesses, of which the test knows which are right: two rounds ahead, one round at a time, and two rounds before all begin again.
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

// Guesses from a list of the right tokens, every fifth one wrong
static const char * const KERNEL = R"(
struct Base { uint stored, rows, words; };
kernel void t_rounds_guess(device Check & next [[buffer(1)]], device Line * lines [[buffer(2)]], device const uint * right [[buffer(3)]], constant Base & p [[buffer(30)]]) {
    if (!next.rows) return;
    const uint known = next.stored - p.stored;
    for (uint i = 1; i < p.rows; ++i) lines[next.row + i] = Line{(right[known + i] + ((known + i)%5 == 3))%p.words, i, i - 1, (2u << i) - 1};
    next.rows = p.rows;
}
)";
constexpr size_t RIGHT = 256;                       // tokens of a chat's list
struct Guessing : Writer {
    Span right;
    uint32_t stored[CHATS] = {};
    Guessing(Engine & e, Model & m) : Writer(e, m), right{e.room(CHATS*RIGHT*4), 0} {}
    bool drafts() const override { return true; }
    void guess(Encoder & e, const Trip & trip) override {
        struct Base { uint32_t stored, rows, words; };
        for (size_t i = 0; i < chats.size(); ++i) e.step("test: guess", "t_rounds_guess", {trip.next_checks + (i + 1)*sizeof(Check), trip.next_lines, right + i*RIGHT*4}, MTLSizeMake(1, 1, 1), MTLSizeMake(1, 1, 1),
            Base{stored[i], uint32_t(each), uint32_t(target.vocabulary())});
    }
};

int main(int argc, char ** argv) { @autoreleasepool {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    need(argc >= 4, "usage: t_rounds CORE_FOLDER MODEL.gguf TOKENS [CHATS]");
    const std::string own = std::string(NSTemporaryDirectory().UTF8String) + "t_rounds." + std::to_string(getpid());
    [NSFileManager.defaultManager createDirectoryAtPath:@(own.c_str()) withIntermediateDirectories:YES attributes:nil error:nil];
    std::ofstream(own + "/t_rounds.metal") << KERNEL;
    Engine engine({argv[1], own});
    [NSFileManager.defaultManager removeItemAtPath:@(own.c_str()) error:nil];
    const auto file = whole(argv[3]);
    const int32_t * text = file.data() + 2 + file[1];
    auto model = open_model(engine, argv[2], 1024, getenv("CORE_EXACT"));
    model->list();
    Guessing writer(engine, *model);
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

    int wrong = 0;
    for (int mode = 0; mode < 4; ++mode) {
        static const char * const MODES[] = {"one row", "guesses, two rounds ahead", "guesses, one round at a time", "guesses, two rounds and a new beginning"};
        const int each = mode ? std::min(4, ROWS/int(n)) : 1;
        std::vector<std::vector<int>> is(n);
        std::vector<std::unique_ptr<Chat>> chats;
        int rounds = 0, most = 0;
        const auto write = [&](bool second) {
            std::vector<int> left(n);
            for (size_t i = 0; i < n; ++i) left[i] = second ? all[i].answer2 : all[i].answer;
            for (;;) {
                std::vector<Writer::Start> starts;
                std::vector<size_t> who;
                for (size_t k = 0; k < n; ++k) {
                    const size_t i = second ? n - 1 - k : k, slot = who.size();
                    if (!left[i]) continue;
                    who.push_back(i);
                    starts.push_back({chats[i].get(), best, left[i], uint32_t(is[i].back())});
                    writer.stored[slot] = uint32_t(chats[i]->stored);
                    auto * to = (uint32_t *) writer.right.buffer.contents + slot*RIGHT;
                    for (size_t t = 0; t < RIGHT; ++t) to[t] = is[i].size() - 1 + t < should[i].size() ? uint32_t(should[i][is[i].size() - 1 + t]) : 0;
                }
                if (starts.empty()) return;
                writer.begin(starts, each);
                const auto read = [&] {
                    const Record * r = writer.next();
                    if (!r) return false;
                    ++rounds;
                    for (size_t k = 0; k < who.size(); ++k) if (const size_t i = who[k]; left[i]) {
                        is[i].insert(is[i].end(), r[k].tokens, r[k].tokens + r[k].kept);
                        left[i] = r[k].done ? 0 : left[i] - int(r[k].kept);
                        most = std::max(most, int(r[k].kept));
                        if (r[k].done == ROUND_FAULT) printf("chat %zu: a score was no number\n", i);
                    }
                    return true;
                };
                if (mode == 3) { writer.send(); writer.send(); while (read()) {} }
                else if (mode == 2) while (writer.send()) read();
                else { while (writer.send()) {} while (read()) while (writer.send()) {} }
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
        int off = 0;
        for (size_t i = 0; i < n; ++i) {
            size_t same = 0;
            while (same < is[i].size() && same < should[i].size() && is[i][same] == should[i][same]) ++same;
            const bool good = same == should[i].size() && is[i].size() == same;
            off += !good;
            if (!good) printf("  chat %zu: %zu tokens, should be %zu, DIFFERENT from number %zu\n", i, is[i].size(), should[i].size(), same);
        }
        if (mode && n <= 4 && most < 2) { printf("  no guess came true, so this shows nothing\n"); ++off; }
        printf("%s: %zu chats together, %d rounds, at most %d rows kept: %s\n", MODES[mode], n, rounds, most, off ? "WRONG" : "good");
        wrong += off;
    }
    return wrong ? 1 : 0;
} }
