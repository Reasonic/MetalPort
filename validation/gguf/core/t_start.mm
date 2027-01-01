// t_start CORE_FOLDER TARGET.gguf DRAFT.gguf PROMPTS: how long the engine takes from its start to the first words, and that nobody has to wait for a kernel that was not prepared.
// PROMPTS: lines "name id id ..." (t_core_tokens). CORE_MODELS: folder of Core ML models. CORE_LATE=1: names of the kernels that were not prepared.
// The system keeps compiled kernels by their content, for all programs. A first start needs kernels that it has not seen: a copy of CORE_FOLDER with "#define rows rows_NUMBER" in
// core.metal, in front of the structures, with a new number each time. The functions' constant then has another name, and nothing else changes.
// In order: the engine, the model, the draft, then at once the first question, and the same again. ALL=1: then all lengths of a prompt's piece, two to eight chats, a temperature, a long
// chat. Fails if any of them needed a kernel that was not prepared, unless CORE_PREPARE=0 turns that off. Without a word about it, this test prepares them.
#include "../../../metalport/gguf/core/muse_draft/writer.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <sstream>

using namespace core;
static double now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char ** argv) { @autoreleasepool {
    const double began = now();
    setenv("CORE_PREPARE", "1", 0);
    if (argc < 5) fail("usage: CORE_FOLDER TARGET DRAFT PROMPTS");
    setvbuf(stdout, nullptr, _IOLBF, 0);
    std::vector<std::vector<int32_t>> prompts;
    { std::ifstream f(argv[4]); std::string line, name; while (std::getline(f, line)) { std::istringstream s(line); s >> name; prompts.emplace_back(); for (int t; s >> t;) prompts.back().push_back(t); } }
    need(prompts.size() > 1 && prompts[0].size() > 40, "no prompts");
    Engine engine({argv[1]});
    const double kernels = now();
    auto target = open_model(engine, argv[2], 4096, false);
    const double model = now();
    muse_draft::Writer writer(engine, *target, argv[3]);
    writer.walk();
    const double ready = now();
    printf("the kernels' sources %.0f ms, the model %.0f, the draft %.0f, together %.0f. %d kernels prepared\n", kernels - began, model - kernels, ready - model, ready - began, engine.prepared);
    const auto answer = [&](std::vector<std::vector<int32_t>> texts, int rounds, double temperature, const char * say) {
        const Wish w = wish(target->vocabulary(), temperature, temperature ? 40 : 0, temperature ? 0.9 : 1, 0, 1, {});
        std::vector<std::unique_ptr<Chat>> chats;
        std::vector<Writer::Start> starts;
        const int late = engine.late;
        const double from = now();
        double first = 0;
        for (auto & t : texts) {
            chats.push_back(writer.chat());
            const float * s = writer.read(*chats.back(), t.data(), int(t.size()));
            const int token = choose(s, w, uint32_t(t.size()));
            need(token >= 0, "the scores are no numbers");
            if (!first) first = now() - from;
            starts.push_back({chats.back().get(), w, 4000 - int(t.size()), uint32_t(token)});
        }
        const double read = now();
        writer.begin(starts, std::min(writer.rows(), ROWS/int(texts.size())));
        int got = 0;
        double one = 0;
        for (; got < rounds; ++got) { while (got + writer.rounds.under_way() < rounds && writer.send()) {} if (!writer.next()) break; if (!got) one = now() - read; }
        const double all = now() - read;
        while (writer.next()) {}
        if (say) printf("%s: %zu tokens, first word after %.0f ms, first round %.0f ms, %d rounds %.0f ms. Kernels nobody had prepared: %d\n", say, texts[0].size(), first, one, got, all, engine.late - late);
    };
    const auto head = [&](size_t n) { std::vector<int32_t> v; for (size_t i = 0; v.size() < n; ++i) { const auto & p = prompts[i%prompts.size()]; v.insert(v.end(), p.begin(), p.end()); } v.resize(n); return v; };
    answer({head(180)}, 8, 0, "the first question");
    printf("from the program's start to its end %.0f ms\n", now() - began);
    answer({head(180)}, 8, 0, "the same again");
    engine.wait();
    printf("all kernels were there %.0f ms after the program's start\n", now() - began);
    answer({head(180)}, 8, 0, "once more");
    if (getenv("ALL")) {
        answer({head(28)}, 4, 0.7, "with a temperature");
        for (int n = 1; n <= 256; n += n < 40 ? 1 : 13) answer({head(size_t(n))}, 0, 0, nullptr);
        for (int n = 2; n <= CHATS; ++n) answer(std::vector<std::vector<int32_t>>(size_t(n), head(20)), 3, 0, nullptr);
        answer({head(2500)}, 4, 0, "a long chat");
    }
    const bool off = getenv("CORE_PREPARE") && !atoi(getenv("CORE_PREPARE")), bad = engine.late && !off;
    printf("%s: %d kernels were needed that nobody had prepared\n", bad ? "FAILED" : "good", engine.late);
    return bad;
} }
