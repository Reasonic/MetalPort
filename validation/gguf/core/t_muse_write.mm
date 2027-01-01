// t_muse_write CORE_FOLDER TARGET.gguf DRAFT.gguf PROMPTS [TOKENS] [ROWS]: Muse writes answers on the engine, with its draft, rounds sent ahead.
// PROMPTS: a line "name id id ..." for each (t_core_tokens). Greedy. For every text: tokens, tokens a round, ms a round, tokens/s from the first token on.
// PLAIN=3: the first three texts are also written row by row without a draft, and compared. PAIRS=1: then two chats at once, 8 rows each if ROWS is 16.
// TEMPERATURE=70: in hundredths, with seed SEED=1; TOP_K=64, TOP_P=95 (hundredths). PLAIN then compares with the processor's own choice, with the same noise. LUCK=0: the draft doesn't know the noise. COPIES=0: no guesses from the text. SKIP=0: the draft runs even if its guesses are not used.
// PAUSE=12 PAUSE_AT=6: waits 12 s before the seventh text. GAPS=1: the rounds' times in each quarter of a text
// CORE_PARTS=1: how long check, choice and the rest take in a round, and the parts of the prompts. TEXTS=n: only the first n. SHOW=1: the tokens of each answer
// LATER=file: the draft gets that file's small table in the middle of an answer, between two rounds. Each text is written without the table, with the change in the middle, and with
// the table from the start: always the same answer. TEXTS says how many.
// OTHER="NAME=VALUE ..." and OTHER_DRAFT=file: a second draft beside the first, made with these settings. Each text is then written with both, one right after the other, the order changes from
// text to text, and both must write the same answer. So both meet the same warm chip. Needs 2 GB more.
#include "../../../metalport/gguf/core/muse_draft/writer.h"
#include "../../../metalport/gguf/core/muse_draft/copy.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <ctime>
#include <fstream>
#include <functional>
#include <map>
#include <sstream>
#include <unistd.h>

using namespace core;
static double now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static int setting(const char * name, int other) { const char * v = getenv(name); return v ? atoi(v) : other; }
static const std::vector<int> ENDS = {200001, 200008};
static Wish wanted(int words) { return wish(words, setting("TEMPERATURE", 0)/100.0, setting("TOP_K", 0), setting("TOP_P", 100)/100.0, 0, uint64_t(setting("SEED", 1)), ENDS); }

struct Answer { std::vector<int> tokens; int rounds = 0; double first = 0, ms = 0; std::vector<double> gaps; int copies = 0, guesses = 0, kept = 0; };      // copies: rounds whose guesses came from the text
// change: called once, after ten rounds, while none is under way
static std::vector<Answer> write(muse_draft::Writer & w, const std::vector<std::vector<int32_t>> & prompts, int want, int rows, const std::function<void()> & change = {}) {
    std::vector<Answer> out(prompts.size());
    std::vector<std::unique_ptr<Chat>> chats;
    std::vector<muse_draft::Writer::Start> starts;
    const Wish wish = wanted(w.target.vocabulary());
    for (size_t i = 0; i < prompts.size(); ++i) {
        chats.push_back(w.chat());
        const double began = now();
        const float * s = w.read(*chats[i], prompts[i].data(), int(prompts[i].size()));
        const int first = choose(s, wish, uint32_t(prompts[i].size()));
        need(first >= 0, "the prompt's scores are no numbers");
        out[i].first = now() - began;
        out[i].tokens.push_back(first);
        starts.push_back({chats[i].get(), wish, want - 1, uint32_t(first)});
    }
    const double began = now();
    double before = began;
    w.begin(starts, rows);
    while (w.send()) {}
    std::vector<bool> over(prompts.size(), false);
    int seen = 0;
    while (true) {
        const Record * r = w.next();
        if (!r) {
            if (!change || seen < 10) break;
            change(); seen = -1000000;
            while (w.send()) {}
            continue;
        }
        if (!change || ++seen < 10) while (w.send()) {}
        const double at = now();
        for (size_t i = 0; i < prompts.size(); ++i) {
            if (over[i]) continue;
            auto & a = out[i];
            a.tokens.insert(a.tokens.end(), r[i].tokens, r[i].tokens + r[i].kept);
            ++a.rounds; a.ms = at - began; a.gaps.push_back(at - before);
            if ((over[i] = r[i].done) && r[i].done == ROUND_FAULT) printf("  a score was no number\n");
        }
        before = at;
    }
    for (size_t i = 0; i < prompts.size(); ++i) { const auto & c = *(const muse_draft::Copy *) static_cast<muse_draft::Memory &>(*chats[i]->extra).text.contents; out[i].copies = int(c.copies); out[i].guesses = int(c.guesses); out[i].kept = int(c.kept); }
    return out;
}
// Row by row, chosen on the processor. other: what the rounds wrote. At the first place where it is another token, says how far the two were apart
static std::vector<int> plain(Model & m, const std::vector<int32_t> & prompt, int want, const std::vector<int> & other, std::string & note) {
    auto chat = m.chat();
    const Wish wish = wanted(m.vocabulary());
    std::vector<int> out;
    const float * s = m.read(*chat, prompt.data(), int(prompt.size()));
    while (true) {
        const size_t n = out.size(); const auto place = uint32_t(prompt.size() + n);
        const int t = choose(s, wish, place);
        need(t >= 0, "a score is no number");
        if (note.empty() && n < other.size() && other[n] != t) {
            const int o = other[n]; char text[200];
            snprintf(text, sizeof text, "%d and not %d, scores %.4f apart", o, t, double(s[t] - s[o]));
            note = text;
            if (wish.cold) {
                const Allowed * mine = nullptr, * theirs = nullptr; const auto all = allowed(s, wish);
                for (const auto & one : all) { if (int(one.token) == t) mine = &one; if (int(one.token) == o) theirs = &one; }
                auto value = [&](const Allowed & one) { return round_luck(one.far, one.token, place, wish.seed[0], wish.seed[1])/double(ROUND_ONE); };
                if (theirs) snprintf(text, sizeof text, ", with the noise %.4f", value(*mine) - value(*theirs));
                else snprintf(text, sizeof text, ", which a filter cuts away here: %.4f behind the best, the last one left %.4f", double(round_gap(round_fixed(s[all[0].token]), round_fixed(s[o])))/1048576, all.back().gap/1048576.0);
                note += text;
            }
        }
        out.push_back(t);
        if (int(out.size()) >= want || std::find(ENDS.begin(), ENDS.end(), t) != ENDS.end()) return out;
        const int32_t next = t;
        s = m.check({{chat.get(), &next, 1, false}});
    }
}
static std::string parts(const Answer & a, const Answer & b) {      // "yes", or from which token on not
    if (a.tokens == b.tokens) return "yes";
    size_t n = 0;
    while (n < a.tokens.size() && n < b.tokens.size() && a.tokens[n] == b.tokens[n]) ++n;
    return "no from token " + std::to_string(n);
}
struct Sum { double ms = 0; int tokens = 0, rounds = 0; std::vector<double> gaps; };
static void pairs(muse_draft::Writer & one, muse_draft::Writer & two, const std::vector<std::string> & names, const std::vector<std::vector<int32_t>> & prompts, int want, int rows) {
    muse_draft::Writer * const both[2] = {&one, &two};
    Sum sum[2];
    int other = 0;
    auto run = [&](int k, size_t i, int tokens) {
        for (int n = 0; n < muse_draft::TAKEN; ++n) (*one.target.lend().taken)[muse_draft::TAKEN_LAYERS[n]] = both[k]->draft.taken[n];
        return write(*both[k], {prompts[i]}, tokens, rows)[0];
    };
    run(0, 0, 24); run(1, 0, 24);                       // pipelines
    for (size_t i = 0; i < names.size(); ++i) @autoreleasepool {
        Answer a[2];
        char clock[2][16];
        for (int v = 0; v < 2; ++v) {
            const int k = (v + int(i)) % 2;
            const time_t t = time(nullptr); strftime(clock[k], 16, "%H:%M:%S", localtime(&t));
            a[k] = run(k, i, want);
            sum[k].ms += a[k].ms; sum[k].tokens += int(a[k].tokens.size()) - 1; sum[k].rounds += a[k].rounds; sum[k].gaps.insert(sum[k].gaps.end(), a[k].gaps.begin() + long(std::min<size_t>(a[k].gaps.size(), 2)), a[k].gaps.end());
        }
        other += a[0].tokens != a[1].tokens;
        printf("%-8s", names[i].c_str());
        for (int k = 0; k < 2; ++k) printf("  %s %s %.1f tokens/s, %.2f a round of %.1f ms", k ? "other" : "first", clock[k], double(a[k].tokens.size() - 1)/a[k].ms*1e3, double(a[k].tokens.size() - 1)/a[k].rounds, a[k].ms/a[k].rounds);
        printf("  same answer: %s\n", a[0].tokens == a[1].tokens ? "yes" : "no");
        const auto n = size_t(std::mismatch(a[0].tokens.begin(), a[0].tokens.begin() + long(std::min(a[0].tokens.size(), a[1].tokens.size())), a[1].tokens.begin()).first - a[0].tokens.begin());
        if (n < a[0].tokens.size() && n < a[1].tokens.size()) {         // both words' scores behind the same text, read as a prompt
            std::vector<int32_t> text = prompts[i];
            text.insert(text.end(), a[0].tokens.begin(), a[0].tokens.begin() + long(n));
            auto chat = one.target.chat();
            const float * s = one.target.read(*chat, text.data(), int(text.size()));
            std::vector<float> all(s, s + one.target.vocabulary());
            const float x = all[size_t(a[0].tokens[n])], y = all[size_t(a[1].tokens[n])];
            std::sort(all.rbegin(), all.rend());
            printf("         other from token %zu: %d or %d, scores read as a prompt %.4f and %.4f. The three best: %.4f %.4f %.4f\n", n, a[0].tokens[n], a[1].tokens[n], x, y, all[0], all[1], all[2]);
        }
        fflush(stdout);
    }
    for (int k = 0; k < 2; ++k) printf("%s: %.2f tokens/s over all texts, %.3f tokens a round, %.2f ms a round\n", k ? "other" : "first", sum[k].tokens/sum[k].ms*1e3, double(sum[k].tokens)/sum[k].rounds, sum[k].ms/sum[k].rounds);
    printf("other against first: %+.2f%% tokens/s, %d of %zu answers differ\nfinished\n", (sum[1].tokens/sum[1].ms/(sum[0].tokens/sum[0].ms) - 1)*100, other, names.size());
}
static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v.empty() ? 0 : v[v.size()/2]; }

int main(int argc, char ** argv) { @autoreleasepool {
    if (argc < 5) fail("usage: CORE_FOLDER TARGET DRAFT PROMPTS [TOKENS] [ROWS]");
    Engine engine({argv[1]});
    const int want = argc > 5 ? atoi(argv[5]) : 200, rows = argc > 6 ? atoi(argv[6]) : engine.chip.unit ? 16 : 8;
    std::vector<std::string> names; std::vector<std::vector<int32_t>> prompts;
    { std::ifstream f(argv[4]); std::string line; while (std::getline(f, line) && int(names.size()) < setting("TEXTS", 12)) { std::istringstream s(line); std::string n; s >> n; names.push_back(n); prompts.emplace_back(); for (int t; s >> t;) prompts.back().push_back(t); } }
    need(!names.empty(), "no prompts");
    double began = now();
    auto target = open_model(engine, argv[2], 4096, false);
    muse_draft::Writer writer(engine, *target, argv[3]);
    writer.draft.copies = setting("COPIES", 1); writer.draft.skip = setting("SKIP", 1); writer.same_luck = setting("LUCK", 1);
    printf("%s, %d rows, loaded in %.1f s\n", engine.chip.device.name.UTF8String, rows, (now() - began)/1e3);
    target->list(); writer.draft.list();
    if (const char * from = getenv("LATER")) {
        File f(from);
        const auto & asks = f.tensors.at("small_asks.weight"), & table = f.tensors.at("small_table.weight");
        std::vector<uint8_t> a(asks.bytes), b(table.bytes);
        f.read(asks, a.data()); f.read(table, b.data());
        std::vector<std::vector<Answer>> all;
        for (const auto & p : prompts) all.push_back(write(writer, {p}, want, rows));
        bool good = true;
        for (size_t i = 0; i < prompts.size(); ++i) @autoreleasepool {
            muse_draft::Writer fresh(engine, *target, argv[3]);         // without the table again
            double took = 0;
            const auto middle = write(fresh, {prompts[i]}, want, rows, [&] { const double at = now(); need(fresh.draft.small(a, int(asks.ne[1]), b, int(table.ne[0])), "no way for the small table"); took = now() - at; });
            const auto after = write(fresh, {prompts[i]}, want, rows);
            good &= all[i][0].tokens == middle[0].tokens && middle[0].tokens == after[0].tokens;
            printf("%-8s %zu tokens, rounds without the table %d, with the change after ten %d, with the table %d. Same answer: %s, %s\n", names[i].c_str(), middle[0].tokens.size(), all[i][0].rounds, middle[0].rounds, after[0].rounds,
                parts(all[i][0], middle[0]).c_str(), parts(middle[0], after[0]).c_str());
            if (middle[0].gaps.size() > 13) printf("         the change took %.0f ms, the three rounds behind it %.0f, %.0f and %.0f ms, the middle round %.0f ms\n", took, middle[0].gaps[10] - took, middle[0].gaps[11], middle[0].gaps[12], median(middle[0].gaps));
            fflush(stdout);
        }
        printf(good ? "finished\n" : "FAILED\n");
        return !good;
    }
    if (const char * other = getenv("OTHER")) {
        std::istringstream s(other);
        std::map<std::string, std::string> before;
        for (std::string n; s >> n;) { const auto at = n.find('='); need(at != std::string::npos, "OTHER"); const auto name = n.substr(0, at); before[name] = getenv(name.c_str()) ? getenv(name.c_str()) : ""; setenv(name.c_str(), n.c_str() + at + 1, 1); }
        muse_draft::Writer second(engine, *target, getenv("OTHER_DRAFT") ? getenv("OTHER_DRAFT") : argv[3]);
        for (const auto & [name, value] : before) if (value.empty()) unsetenv(name.c_str()); else setenv(name.c_str(), value.c_str(), 1);
        printf("the other draft\n"); second.draft.list();
        pairs(writer, second, names, prompts, want, rows);
        return 0;
    }
    std::vector<double> rates, gaps; int tokens = 0, rounds = 0, same = 0, compared = 0;
    write(writer, {prompts[0]}, 24, rows);              // pipelines
    engine.times.clear();
    for (size_t i = 0; i < names.size(); ++i) @autoreleasepool {
        if (setting("PAUSE", 0) && int(i) == setting("PAUSE_AT", 0)) { printf("pause of %d s\n", setting("PAUSE", 0)); usleep(useconds_t(setting("PAUSE", 0))*1000000); }
        const auto a = write(writer, {prompts[i]}, want, rows)[0];
        const double rate = double(a.tokens.size() - 1)/a.ms*1e3;
        rates.push_back(rate); gaps.insert(gaps.end(), a.gaps.begin() + std::min<size_t>(a.gaps.size(), 2), a.gaps.end()); tokens += int(a.tokens.size()) - 1; rounds += a.rounds;
        printf("%-8s prompt %3zu in %4.0f ms, %3zu tokens in %2d rounds: %.2f a round, %.1f ms a round, %.1f tokens/s", names[i].c_str(), prompts[i].size(), a.first, a.tokens.size(), a.rounds, double(a.tokens.size() - 1)/a.rounds, median(a.gaps), rate);
        if (a.copies) printf(", %d rounds copied, %d of their %d guesses right", a.copies, a.kept, a.guesses);
        if (getenv("GAPS")) {           // the middle round of each quarter of the text, and what the system says about heat (0 to 3)
            const size_t n = a.gaps.size();
            printf(", quarters");
            for (size_t q = 0; q < 4 && n >= 12; ++q) printf(" %.1f", median({a.gaps.begin() + long(q*n/4), a.gaps.begin() + long((q + 1)*n/4)}));
            printf(" ms, heat %d", int(NSProcessInfo.processInfo.thermalState));
        }
        if (int(i) < setting("PLAIN", 0)) {
            std::string note;
            const auto b = plain(*target, prompts[i], want, a.tokens, note);
            const auto n = size_t(std::mismatch(a.tokens.begin(), a.tokens.begin() + long(std::min(a.tokens.size(), b.size())), b.begin()).first - a.tokens.begin());
            ++compared; same += n == a.tokens.size() && n == b.size();
            if (n == a.tokens.size() && n == b.size()) printf(", same as row by row"); else printf(", other than row by row from token %zu: %s", n, note.c_str());
        }
        printf("\n");
        if (getenv("SHOW")) { for (int t : a.tokens) printf(" %d", t); printf("\n"); }
        fflush(stdout);
    }
    if (engine.stamps) engine.report(rounds);
    printf("middle of %zu texts: %.1f tokens/s, %.2f tokens a round, %.1f ms a round", rates.size(), median(rates), double(tokens)/rounds, median(gaps));
    if (compared) printf(", %d of %d the same as row by row", same, compared);
    printf("\n");
    if (getenv("PAIRS") && names.size() > 1) for (size_t i = 0; i + 1 < names.size() && i < 4; i += 2) {
        const auto one = write(writer, {prompts[i]}, want, 8)[0], two = write(writer, {prompts[i + 1]}, want, 8)[0];
        const auto both = write(writer, {prompts[i], prompts[i + 1]}, want, 8);
        printf("%s and %s at once, 8 rows each: %.1f tokens/s together, alone %.1f and %.1f, same answers as alone: %s, %s\n", names[i].c_str(), names[i + 1].c_str(), double(both[0].tokens.size() + both[1].tokens.size() - 2)/std::max(both[0].ms, both[1].ms)*1e3,
            double(one.tokens.size() - 1)/one.ms*1e3, double(two.tokens.size() - 1)/two.ms*1e3, parts(one, both[0]).c_str(), parts(two, both[1]).c_str());
    }
    printf("finished\n");
} }
