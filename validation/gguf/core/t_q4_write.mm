// t_q4_write CORE_FOLDER TARGET.gguf DRAFT.gguf PROMPTS [TOKENS]: Qwen4 writes answers on the engine with its draft, greedy, one text after the other, in some of these ways
//   plain   one row a round, no draft
//   eight   7 guesses in every round
//   rule    as many guesses as are worth their time, the draft looks at the common part of the vocabulary while the text stays there
//   whole   as rule, but it always looks at the whole vocabulary
// which take turns from text to text. All must write the same. Where one doesn't, the scores of both words behind the same text say how near they are.
// PROMPTS: a line "name id id ..." for each. WARM=n: the first n only warm up, with 32 tokens in each way, and don't count. TEXTS=n: only the first n that count. WAYS=plain,eight,rule,whole. CORE_PARTS=1: how long check, choice and the rest take.
#include "../../../metalport/gguf/core/qwen4_draft/writer.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <fstream>
#include <sstream>

using namespace core;
static double now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
struct Answer { std::vector<int> tokens; int rounds = 0, guesses = 0, copies = 0; double ms = 0, first = 0; std::vector<double> by[9]; };       // by: ms of the rounds with so many rows
static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v.empty() ? 0 : v[v.size()/2]; }

static Answer write(Writer & w, qwen4_draft::Writer * draft, const std::vector<int32_t> & prompt, int want, int rows) {
    Answer out;
    auto chat = w.chat();
    const Wish best = wish(w.target.vocabulary(), 0, 0, 1, 0, 1, {248044, 248046});
    const double start = now();
    const int first = choose(w.read(*chat, prompt.data(), int(prompt.size())), best, 0);
    need(first >= 0, "the prompt's scores are no numbers");
    out.first = now() - start;
    out.tokens.push_back(first);
    const double began = now(); double before = began;
    w.begin({{chat.get(), best, want - 1, uint32_t(first)}}, rows);
    while (w.send()) {}
    bool over = false;
    while (const Record * r = w.next()) {
        while (w.send()) {}
        const double at = now();
        if (!over) {
            out.tokens.insert(out.tokens.end(), r->tokens, r->tokens + r->kept);
            ++out.rounds; out.ms = at - began;
            if (out.rounds > 2) out.by[std::min(r->rows, 8u)].push_back(at - before);
            if ((over = r->done) && r->done == ROUND_FAULT) printf("  a score was no number\n");
        }
        before = at;
    }
    if (draft && rows > 1) { const auto & m = static_cast<qwen4_draft::Memory &>(*chat->extra); out.guesses = int(m.learnt().guesses + m.copy().guesses); out.copies = int(m.copy().copies); }
    return out;
}

int main(int argc, char ** argv) { @autoreleasepool {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    if (argc < 5) fail("usage: CORE_FOLDER TARGET DRAFT PROMPTS [TOKENS]");
    Engine engine({argv[1]});
    const int want = argc > 5 ? atoi(argv[5]) : 256;
    const char * most = getenv("TEXTS"), * chosen = getenv("WAYS");
    const size_t warm = getenv("WARM") ? size_t(atoi(getenv("WARM"))) : 0;
    std::vector<std::string> names; std::vector<std::vector<int32_t>> prompts;
    { std::ifstream f(argv[4]); std::string line; while (std::getline(f, line) && names.size() < warm + size_t(most ? atoi(most) : 99)) { std::istringstream s(line); std::string n; s >> n; names.push_back(n); prompts.emplace_back(); for (int t; s >> t;) prompts.back().push_back(t); } }
    need(!names.empty(), "no prompts");
    const double began = now();
    size_t longest = 0;
    for (const auto & p : prompts) longest = std::max(longest, p.size());
    auto target = open_model(engine, argv[2], int(longest) + want + 3*ROWS, false);        // room for the rounds under way too, or an answer would end early
    Writer alone(engine, *target);
    qwen4_draft::Writer writer(engine, *target, argv[3]);
    printf("%s, loaded in %.1f s\n", engine.chip.device.name.UTF8String, (now() - began)/1e3);
    target->list(); writer.draft.list();
    std::vector<std::string> ways; { std::istringstream s(chosen ? chosen : "plain,eight,rule"); for (std::string n; std::getline(s, n, ',');) ways.push_back(n); }
    const auto run = [&](const std::string & way, size_t i, int tokens) {
        writer.draft.rule.fixed = way == "eight";
        writer.draft.words_used = way == "rule" ? qwen4_draft::Draft::BY_TEXT : qwen4_draft::Draft::ALL;
        return way == "plain" ? write(alone, nullptr, prompts[i], tokens, 1) : write(writer, &writer, prompts[i], tokens, 8);
    };
    for (const auto & way : ways) for (size_t i = 0; i < std::max(warm, size_t(1)); ++i) run(way, i, warm ? 32 : 24);           // pipelines
    names.erase(names.begin(), names.begin() + long(warm)); prompts.erase(prompts.begin(), prompts.begin() + long(warm));
    need(!names.empty(), "no prompts that count");
    struct Sum { double ms = 0; int tokens = 0, rounds = 0, guesses = 0, differ = 0; std::vector<double> by[9]; std::map<std::string, std::pair<double, int>> times; };
    std::map<std::string, Sum> sums;
    for (size_t i = 0; i < names.size(); ++i) @autoreleasepool {
        std::map<std::string, Answer> all;
        for (size_t v = 0; v < ways.size(); ++v) {
            const auto & way = ways[(v + i)%ways.size()];
            engine.times.clear();
            const auto & a = all[way] = run(way, i, want);
            auto & s = sums[way];
            s.ms += a.ms; s.tokens += int(a.tokens.size()) - 1; s.rounds += a.rounds; s.guesses += a.guesses;
            for (int r = 0; r < 9; ++r) s.by[r].insert(s.by[r].end(), a.by[r].begin(), a.by[r].end());
            for (const auto & [n, t] : engine.times) { s.times[n].first += t.first; s.times[n].second += t.second; }
        }
        printf("%-8s %3zu tokens", names[i].c_str(), all[ways[0]].tokens.size());
        for (const auto & way : ways) { const auto & a = all[way]; const double n = double(a.tokens.size() - 1); printf(" | %s %.1f tokens/s, %.2f a round of %.1f ms and %.1f rows", way.c_str(), n/a.ms*1e3, n/a.rounds, a.ms/a.rounds, 1 + double(a.guesses)/a.rounds); }
        printf("\n");
        const auto & a = all[ways[0]].tokens;
        for (const auto & way : ways) if (const auto & o = all[way].tokens; o != a) {
            ++sums[way].differ;
            size_t n = 0; while (n < a.size() && n < o.size() && a[n] == o[n]) ++n;
            if (n == a.size() || n == o.size()) { printf("         %s: %zu tokens, %s %zu\n", ways[0].c_str(), a.size(), way.c_str(), o.size()); continue; }
            std::vector<int32_t> text = prompts[i]; text.insert(text.end(), a.begin(), a.begin() + long(n));
            auto chat = target->chat();
            const float * s = target->read(*chat, text.data(), int(text.size()));
            const float top = *std::max_element(s, s + target->vocabulary());
            printf("         %s and %s part at token %zu: %d or %d, %.4f and %.4f below the best score there\n", ways[0].c_str(), way.c_str(), n, a[n], o[n], top - s[a[n]], top - s[o[n]]);
        }
    }
    for (const auto & way : ways) {
        const auto & s = sums[way];
        printf("%s: %.1f tokens/s over %zu texts, %.3f tokens a round, %.2f ms a round, %.2f rows, %d answers differ from %s\n", way.c_str(), s.tokens/s.ms*1e3, names.size(), double(s.tokens)/s.rounds, s.ms/s.rounds, 1 + double(s.guesses)/s.rounds, s.differ, ways[0].c_str());
        printf("    middle ms of a round by rows:"); for (int r = 1; r < 9; ++r) if (!s.by[r].empty()) printf("  %d: %.2f (%zu)", r, median(s.by[r]), s.by[r].size());
        printf("\n");
        for (const auto & [n, t] : s.times) if (t.second && !n.rfind("round", 0)) printf("    %s %.2f ms\n", n.c_str(), t.first/t.second*1e3);
    }
    printf("%.1f GB of memory for weights and places\nfinished\n", double(target->resident + writer.draft.resident)/1e9);
    return 0;
} }
