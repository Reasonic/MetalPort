// t_muse_spread KERNELS TARGET.gguf PROMPTS ANSWERS TEXT OTHER [PLACES]: where an answer could become another one, because checks of other sizes round differently.
// PROMPTS and ANSWERS: what t_muse_write reads, and what it prints with SHOW=1. OTHER: the text of a second chat.
// At every place of TEXT's answer, the lead of the best token over the second, both as the check of 1 row sees them. Then the same lead in checks of 8 rows, which
// begin at each of 8 places, and in checks of 16 rows in which another chat has the first 8. A place where a check chooses another token is normal if the lead
// there is as small as these leads usually differ. Otherwise it is a fault. AT=n: place n is printed in any case.
#include "../../../metalport/gguf/core/model.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <sstream>

using namespace core;
using Tokens = std::vector<int32_t>;

static Tokens numbers(std::istringstream & s) { Tokens v; for (int t; s >> t;) v.push_back(t); return v; }
static std::map<std::string, Tokens> read(const char * path, bool answers) {
    std::map<std::string, Tokens> out;
    std::ifstream f(path); std::string line, name;
    while (std::getline(f, line)) {
        std::istringstream s(line);
        if (answers && !line.empty() && line[0] == ' ') { if (!name.empty() && line.find_first_not_of(" 0123456789") == std::string::npos) out[name] = numbers(s); name.clear(); continue; }
        s >> name;
        if (!answers) out[name] = numbers(s);
    }
    return out;
}

int main(int argc, char ** argv) { @autoreleasepool {
    if (argc < 7) fail("usage: KERNELS TARGET PROMPTS ANSWERS TEXT OTHER [PLACES]");
    const std::string folder = argv[1];
    Engine engine({folder, folder + "/muse", folder + "/muse_draft"});
    auto model = open_model(engine, argv[2], 4096, false);
    const auto prompts = read(argv[3], false), answers = read(argv[4], true);
    for (int i : {5, 6}) need(prompts.count(argv[i]) && answers.count(argv[i]), "no such text");
    const Tokens prompt = prompts.at(argv[5]), answer = answers.at(argv[5]), prompt2 = prompts.at(argv[6]), answer2 = answers.at(argv[6]);
    const int places = std::min(argc > 7 ? atoi(argv[7]) : 256, int(answer.size())), words = model->vocabulary(); const auto count = size_t(places);
    struct Seen { int best = 0; float lead = 0; };
    std::vector<int> first(count), second(count); std::vector<std::vector<Seen>> seen;
    auto note = [&](std::vector<Seen> & to, int place, const float * s) {
        if (place >= places) return;
        const int best = int(std::max_element(s, s + words) - s); const auto p = size_t(place);
        if (seen.empty()) { first[p] = best; int b = best ? 0 : 1; for (int t = 0; t < words; ++t) if (t != best && s[t] > s[b]) b = t; second[p] = b; }
        to[p] = {best, s[first[p]] - s[second[p]]};
    };
    // from: rows of 1 before the checks of `rows`, so that they begin there. with: another chat in the same checks, before this one
    auto run = [&](int rows, int from, bool with) {
        std::vector<Seen> v(count, Seen{-1, NAN});
        auto chat = model->chat(), other = model->chat();
        note(v, 0, model->read(*chat, prompt.data(), int(prompt.size())));
        if (with) model->read(*other, prompt2.data(), int(prompt2.size()));
        for (int at = 0, at2 = 0; at + 1 < places;) {
            const int n = at < from ? 1 : std::min(rows, int(answer.size()) - at);
            const bool both = with && n == rows && at2 + rows <= int(answer2.size());
            const float * s = both ? model->check({{other.get(), answer2.data() + at2, rows, false}, {chat.get(), answer.data() + at, n, false}}) : model->check({{chat.get(), answer.data() + at, n, false}});
            if (both) { at2 += rows; s += size_t(rows)*size_t(words); }
            for (int r = 0; r < n; ++r) note(v, at + r + 1, s + size_t(r)*size_t(words));
            at += n;
        }
        seen.push_back(v);
    };
    run(1, 0, false);
    for (int from = 0; from < 8; ++from) run(8, from, false);
    run(8, 0, true); run(8, 4, true);
    auto spread = [&](size_t a, size_t b, const char * what) {
        std::vector<double> d; double sum = 0;
        for (size_t i = a; i < b; ++i) for (size_t p = 0; p < count; ++p) { const double v = std::fabs(double(seen[i][p].lead) - double(seen[0][p].lead)); d.push_back(v); sum += v*v; }
        std::sort(d.begin(), d.end());
        printf("%s: the lead differs from that with 1 row by %.4f rms, half below %.4f, 99%% below %.4f, most %.4f\n", what, std::sqrt(sum/double(d.size())), d[d.size()/2], d[d.size()*99/100], d.back());
    };
    printf("%s, %d places\n", argv[5], places);
    spread(1, 9, "checks of 8 rows"); spread(9, 11, "two chats, 16 rows");
    for (size_t p = 0; p < count; ++p) {
        bool other = answer[p] != first[p];
        for (const auto & v : seen) other |= v[p].best != first[p];
        if (getenv("AT") && atoi(getenv("AT")) == int(p)) other = true;
        if (!other) continue;
        printf("place %zu: answer %d, 1 row %d before %d by %.4f. 8 rows, by where they begin:", p, answer[p], first[p], second[p], seen[0][p].lead);
        for (size_t i = 1; i < 9; ++i) printf(" %+.4f", seen[i][p].lead);
        printf(". Two chats: %+.4f %+.4f\n", seen[9][p].lead, seen[10][p].lead);
    }
    std::vector<size_t> order(count, 0); for (size_t i = 0; i < order.size(); ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](size_t a, size_t b) { return seen[0][a].lead < seen[0][b].lead; });
    printf("smallest leads with 1 row:"); for (size_t i = 0; i < 6 && i < order.size(); ++i) printf(" %.4f at %zu", seen[0][order[i]].lead, order[i]); printf("\nfinished\n");
} }
