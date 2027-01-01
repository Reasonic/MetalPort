// The copies of copy.metal against RepeatedText of repeated_text.h, on made up answers that copy, change and go on. Processor only.
// clang++ -std=c++20 -fobjc-arc -O2 metalport/gguf/core/tests/t_draft_copy.mm -framework Foundation -framework Metal -o /tmp/t_draft_copy
#include "../muse_draft/copy.h"
#include "../../repeated_text.h"
#include <cstdio>
#include <random>
using namespace muse_draft;

int main() {
    std::mt19937 g(7);
    auto below = [&](uint n) { return uint(g()%n); };
    int checks = 0, copies = 0, wrong = 0;
    for (int text = 0; text < 400; ++text) {
        const uint rows = text%2 ? 8 : 16, words = text%3 ? 5000 : 3, control = 4990;
        std::vector<uint> all;
        const uint prompt = 60 + below(900);
        while (all.size() < prompt) {
            if (all.size() > 80 && !below(40)) { const uint from = below(uint(all.size()) - 60), n = 20 + below(40); for (uint i = 0; i < n; ++i) all.push_back(all[from + i]); }
            else all.push_back(below(words));
        }
        all.resize(prompt);
        Copy mine{prompt + 1, 0, 0, 0, 0, 0, {}};
        RepeatedText today;
        all.push_back(below(words));
        // the answer that will be written: stretches of the prompt and new words
        std::vector<uint> answer;
        while (answer.size() < 800) { if (below(3)) { const uint from = below(prompt - 50), n = 30 + below(std::min(300u, prompt - from - 30)); for (uint i = 0; i < n && from + i < prompt; ++i) answer.push_back(all[from + i]); } else for (uint i = below(12); i; --i) answer.push_back(below(words)); }
        for (size_t at = 0; at + 20 < answer.size();) {
            const uint last = uint(all.size()) - 1;
            std::vector<Line> lines(rows, Line{all.back(), 0, 0, 1});
            uint best = 0, place = 0, got = 1;
            if (mine.easy && last >= COPY_MATCH) {
                for (uint i = COPY_MATCH - 1; i < std::min(last, mine.prompt); ++i) if (const uint same = copy_same(all.data(), i, last); same && same >= best) { best = same; place = i; }
                got = copy_lines(mine, all.data(), best ? place + 1 : 0, rows, control, lines.data());
            }
            const std::vector<int> want = today.propose(std::vector<int>(all.begin(), all.end()), int(rows) - 1, int(rows) - 1, [&](int t) { return uint(t) >= control; });
            bool same = got == want.size() + 1;
            for (uint r = 1; same && r < got; ++r) same = int(lines[r].token) == want[r - 1] && lines[r].depth == r && lines[r].parent == r - 1 && lines[r].sees == (2u << r) - 1;
            for (uint r = got; same && got > 1 && r < rows; ++r) same = lines[r].parent == r;
            ++checks; copies += !want.empty();
            if (!same && wrong++ < 5) printf("text %d, %u tokens: %u guesses, should be %zu\n", text, last + 1, got - 1, want.size());
            // the check: guesses are right as far as the answer goes on like them. Without a copy the draft is right now and then
            uint kept = 1;
            if (got > 1) while (kept < got && lines[kept].token == answer[at + kept - 1]) ++kept; else kept = below(3) ? std::min(8u, rows) : 1 + below(rows);
            for (uint i = 0; i < kept; ++i) all.push_back(answer[at + i]);
            at += kept;
            copy_learn(mine, kept); today.learn(int(kept));
        }
    }
    printf("%d checks, %d copies, %d wrong\n", checks, copies, wrong);
    return wrong || copies < 1000;
}
