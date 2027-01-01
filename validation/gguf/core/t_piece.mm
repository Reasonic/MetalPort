// t_piece CORE_FOLDER MODEL.gguf TOKENS[,TOKENS ...] [STORED+LENGTH ...]: Qwen4's long pieces of a prompt against the same tokens in checks of 16 rows. TOKENS: a text's tokens as numbers.
// Without a list: 300+17, 300+50, 300+190, 300+256, 1950+190 (crosses the 2,048 tokens from which on attention chooses) and 2100+64.
//   1. In sets of 16 rows through every part, inside one submission (Model::in_sets): the scores, and those of the 8 tokens behind it, have to be the same bit for bit.
//   2. With the ways that take the piece at once. Each part gets the right input: behind every part its values are compared and then replaced by the right ones. So every error belongs to one part, and
//      the limit is that way's `error`. A row that took another expert is counted for itself, its output is another sum. Parts that still go in sets may only differ by what the mix before them has rounded. Then the 8 rows behind it, which see all that the piece left in the chat.
//   3. The same freely, without replacing anything: the scores behind it, and the time, 5 times each, in turns with the sets.
//   4. NOISE=N: is a large distance in 3 a fault, or does this place of the text turn any rounding into one? The piece N times with random noise behind every part, as large as 2 found that part's own error in
//      that layer, against the piece without noise. At 9 places, the last token and the 8 behind it.
//      THE RULE, fixed on 1 January 2027 at 13:14, before the first run. The distance is no fault if both hold, otherwise it is one, or a rounding that always goes the same way, and the limit of 1e-2 stays:
//        a. Count: if the pieces are right, they are farther from the checks than all N noises at 1 of N + 1 places. At most three times as many are allowed (and 3 always).
//        b. Size: a case's distance is the geometric mean over its 9 places. That of the pieces, divided by the middle one of the N noises, has a median over all cases of at most 1.5.
//      The places of a case depend on each other, so b counts cases. At least two texts have to be new to all tests of reading. With NOISE the limit of 1e-2 alone is no error.
// CORE_ONLY=qwen4.mix.piece and the like: as in t_core, the way must really have run. CORE_PIECE: most rows of a piece, 256, or 512 for a longer one in the list.
#include "../../../metalport/gguf/core/model.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dispatch/dispatch.h>
#include <fstream>
#include <iterator>
#include <random>
#include <set>
#include <sstream>

using namespace core;
constexpr int BEHIND = 8, TURNS = 5, OTHERS = 500;
static double now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
struct Kept { int stored = 0, turn = 0; std::vector<std::vector<char>> memory; };
static Kept keep(const Chat & chat) {
    Kept k{chat.stored, chat.turn, {}};
    for (const auto & [p, n] : chat.memory()) k.memory.emplace_back(p, p + n);
    return k;
}
static std::unique_ptr<Chat> again(Model & model, const Kept & k, const std::vector<int32_t> & text) {
    auto chat = model.chat();
    chat->stored = k.stored; chat->turn = k.turn;            // its memory depends on them
    model.text(*chat, 0, text.data(), k.stored);
    const auto memory = chat->memory();
    need(memory.size() == k.memory.size(), "a chat's memory has other pieces");
    for (size_t i = 0; i < memory.size(); ++i) { need(memory[i].second == k.memory[i].size(), "a chat's memory has another size"); memcpy(memory[i].first, k.memory[i].data(), memory[i].second); }
    return chat;
}
using Key = std::pair<std::string, int>;
struct Seen { int width = 0; std::vector<float> v; };
static double far(const float * is, const float * should, size_t n) {
    double d = 0, s = 0;
    for (size_t i = 0; i < n; ++i) { const double e = double(is[i]) - should[i]; d += e*e; s += double(should[i])*should[i]; }
    return std::isfinite(d) ? std::sqrt(d/std::max(s, 1e-30)) : 1e9;
}
static double distance(const float * is, const float * should, size_t n) {          // KL
    const double a = *std::max_element(should, should + n), b = *std::max_element(is, is + n);
    double as = 0, bs = 0, kl = 0;
    for (size_t i = 0; i < n; ++i) { as += std::exp(should[i] - a); bs += std::exp(is[i] - b); }
    for (size_t i = 0; i < n; ++i) { const double p = should[i] - a - std::log(as); kl += std::exp(p)*(p - (is[i] - b - std::log(bs))); }
    return std::isfinite(kl) ? kl : 1e9;
}
// The largest error that the long ways of a part may have, of those that have run by now. 0: it only went in sets
static double allowed(const std::string & part) {
    double e = 0;
    for (const auto & w : ways()) if (part == w.part && w.to > ROWS && *w.used >> (ROWS + 1)) e = std::max(e, w.error);
    for (const auto & w : ways()) if (part == w.part && w.to > ROWS && *w.used & 1) e = std::max(e, w.error);
    return e;
}
static std::string part_of(const std::string & name) {
    return name == "ffn_out" ? "qwen4.experts" : name == "attn_output" ? "qwen4.attention" : name == "linear_attn_out" ? "qwen4.delta" : name == "grams" ? "qwen4.ngram" : name == "result_norm" ? "qwen4.last" : "qwen4.mix";
}

int main(int argc, char ** argv) { @autoreleasepool {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    need(argc >= 4, "usage: t_piece CORE_FOLDER MODEL.gguf TOKENS[,TOKENS ...] [STORED+LENGTH ...]");
    struct Case { int stored, rows; };
    std::vector<Case> list;
    for (int a = 4; a < argc; ++a) { Case c; need(sscanf(argv[a], "%d+%d", &c.stored, &c.rows) == 2 && c.stored >= 0 && c.rows > ROWS && c.rows <= WIDEST, "STORED+LENGTH, of 17 to 512 rows"); list.push_back(c); }
    if (list.empty()) list = {{300, 17}, {300, 50}, {300, 190}, {300, 256}, {1950, 190}, {2100, 64}};
    int longest = 0, room = 0;
    for (const auto & c : list) { longest = std::max(longest, c.rows); room = std::max(room, c.stored + c.rows + 2*BEHIND); }
    if (!getenv("CORE_PIECE")) setenv("CORE_PIECE", longest > PIECE ? "512" : "256", 1);
    std::vector<std::vector<int32_t>> texts;
    std::vector<std::string> names;
    std::stringstream all_names(argv[3]);
    for (std::string name; std::getline(all_names, name, ',');) {
        std::ifstream f(name);
        texts.emplace_back((std::istream_iterator<int32_t>(f)), std::istream_iterator<int32_t>());
        need(int(texts.back().size()) >= room, "a text is too short");
        names.push_back(name.substr(name.rfind('/') + 1));
    }
    Engine engine({argv[1]});
    auto model = open_model(engine, argv[2], room, false);
    need(model->in_sets() && model->most >= longest, "this model takes no pieces of that length");
    model->list();
    const int most = model->most;
    const size_t words = size_t(model->vocabulary());
    for (const auto & text : texts) for (const int32_t t : text) need(t >= 0 && size_t(t) < words, "no such token");
    const auto take = [&](const float * s, int rows) { return std::vector<float>(s, s + size_t(rows)*words); };
    bool good = true;
    const int noises = getenv("NOISE") ? atoi(getenv("NOISE")) : 0;
    int places = 0, beyond = 0;                 // of 4: all, and those where the pieces are farther away than every noise
    std::vector<double> sizes;                  // of 4: for each case how much farther
    for (size_t t = 0; t < texts.size(); ++t) { const auto & text = texts[t]; std::map<int, Kept> before; printf("\n%s\n", names[t].c_str()); for (const auto & c : list) { @autoreleasepool {
        printf("\n%d tokens behind %d\n", c.rows, c.stored);
        const int32_t * piece = text.data() + c.stored, * next = piece + c.rows;
        const bool known = before.count(c.stored);
        auto & kept = before[c.stored];
        if (!known) { auto reader = model->chat(); model->most = ROWS; model->read(*reader, text.data(), c.stored); model->most = most; kept = keep(*reader); }
        const auto whole = [&](Chat & chat, bool sets) {
            model->sets_only = sets;
            model->start(chat, piece, c.rows);
            const float * s = model->finish();
            model->sets_only = false;
            need(s, "the piece gave no scores");
            return take(s, 1);
        };

        // What is right: checks of 16 rows, and 8 rows behind them
        std::map<Key, Seen> right, right_behind;
        const auto collect = [&](std::map<Key, Seen> & to, int rows) { return [&to, rows](const char * name, int layer, const float * v, int width) { auto & s = to[{name, layer}]; s.width = width; s.v.insert(s.v.end(), v, v + rows*width); }; };
        std::vector<float> last, behind;
        model->inside = true;
        {
            auto chat = again(*model, kept, text);
            for (int at = 0, n; at < c.rows; at += n) {
                n = std::min(ROWS, c.rows - at);
                model->watch = collect(right, n);
                const auto s = take(model->check({{chat.get(), piece + at, n, false}}), n);
                last.assign(s.end() - long(words), s.end());
            }
            model->watch = collect(right_behind, BEHIND);
            behind = take(model->check({{chat.get(), next, BEHIND, true}}), BEHIND);
            model->watch = nullptr;
        }

        // 1. sets
        {
            auto chat = again(*model, kept, text);
            const auto s = whole(*chat, true), b = take(model->check({{chat.get(), next, BEHIND, true}}), BEHIND);
            const bool same = s == last && b == behind;
            printf("  in sets inside one submission: %s\n", same ? "the same bits" : "OTHER BITS");
            if (!same) { printf("    largest KL: its last token %.2e, the %d behind it %.2e\n", distance(s.data(), last.data(), words), BEHIND, [&] { double k = 0; for (size_t r = 0; r < BEHIND; ++r) k = std::max(k, distance(&b[r*words], &behind[r*words], words)); return k; }()); good = false; }
        }

        // 2. each part alone
        std::map<Key, double> own;              // a part's own error: the middle one of its rows, by their squares
        {
            struct Worst { double most = 0; int layer = 0, row = 0, taken = 0; };
            std::map<std::string, Worst> worst;
            auto chat = again(*model, kept, text);
            std::set<int> other;                                    // rows that took another expert in this layer. Their output is another sum, no error of the arithmetic
            const auto correct = [&](const std::map<Key, Seen> & from, int rows, const char * front) { return [&, rows, front](const char * name, int layer, const float * v, int width) {
                const auto it = from.find({name, layer});
                need(it != from.end() && it->second.width == width && it->second.v.size() == size_t(rows)*size_t(width), "other values than in checks");
                auto & w = worst[std::string(front) + name];
                if (!strcmp(name, "experts")) {                 // whole numbers, in any order. They come in front of ffn_out
                    other.clear();
                    for (int r = 0; r < rows; ++r) {
                        const auto * a = (const int32_t *) v + r*width, * b = (const int32_t *) it->second.v.data() + r*width;
                        for (int k = 0; k < width; ++k) if (std::find(b, b + width, a[k]) == b + width) { ++w.taken; other.insert(r); }
                    }
                    return;
                }
                const bool sum = !strcmp(name, "ffn_out");
                double squares = 0; int counted = 0;
                for (int r = 0; r < rows; ++r) if (!sum || !other.count(r)) { const double e = far(v + r*width, it->second.v.data() + r*width, size_t(width)); squares += e*e; ++counted; if (e > w.most) w = {e, layer, r, 0}; }
                if (!*front) own[{name, layer}] = std::sqrt(squares/std::max(1, counted));
                if (sum) other.clear();
                memcpy(const_cast<float *>(v), it->second.v.data(), it->second.v.size()*4);
            }; };
            model->watch = correct(right, c.rows, "");
            whole(*chat, false);
            model->watch = correct(right_behind, BEHIND, "behind: ");
            model->check({{chat.get(), next, BEHIND, true}});
            model->watch = nullptr;
            const double mix = allowed("qwen4.mix");
            for (const auto & [name, w] : worst) {
                const bool after = name.rfind("behind: ", 0) == 0;
                const std::string plain = after ? name.substr(8) : name;
                if (plain == "experts") {
                    // With the same input only a tie that rounding decides is taken otherwise
                    const int all = (after ? BEHIND : c.rows)*8*40;
                    const bool ok = w.taken*OTHERS <= all;
                    if (w.taken) printf("  %-26s %d other experts taken, of %d, allowed 1 of %d%s\n", name.c_str(), w.taken, all, OTHERS, ok ? "" : "   TOO MANY");
                    good &= ok;
                    continue;
                }
                const std::string part = part_of(plain);
                // Behind the piece a part only differs by what it, or the input that the mix gave it, has left in the chat
                const double limit = part == "qwen4.mix" ? mix : allowed(part) + mix;
                const bool ok = w.most <= limit;
                if (w.most > 0 || !ok) printf("  %-26s largest error %.1e, layer %d, row %d, allowed %.1e%s\n", name.c_str(), w.most, w.layer, w.row, limit, ok ? "" : "   TOO MUCH");
                good &= ok;
            }
        }
        model->inside = false;

        // 3. freely, and the times
        std::vector<double> ms[2], chip[2], away;
        std::vector<float> clean;               // scores of the 9 places, read as a piece
        double kl = 0, kl_behind = 0;
        for (int turn = 0; turn < 2*TURNS; ++turn) {
            const bool sets = turn%4 == 1 || turn%4 == 2;
            auto chat = again(*model, kept, text);
            const double began = now();
            const auto s = whole(*chat, sets);
            ms[sets].push_back(now() - began); chip[sets].push_back(model->times.chip);
            if (sets || turn) continue;
            kl = distance(s.data(), last.data(), words);
            const auto b = take(model->check({{chat.get(), next, BEHIND, true}}), BEHIND);
            away = {kl};
            for (size_t r = 0; r < BEHIND; ++r) { away.push_back(distance(&b[r*words], &behind[r*words], words)); kl_behind = std::max(kl_behind, away.back()); }
            clean = s; clean.insert(clean.end(), b.begin(), b.end());
        }
        for (auto * v : {&ms[0], &ms[1], &chip[0], &chip[1]}) std::sort(v->begin(), v->end());
        printf("  freely: KL %.2e for its last token, at most %.2e for the %d behind it\n", kl, kl_behind, BEHIND);
        printf("  time: %.1f ms, %.1f on the chip, %.3f ms a token | in sets %.1f ms, %.1f on the chip\n", ms[0][TURNS/2], chip[0][TURNS/2], ms[0][TURNS/2]/c.rows, ms[1][TURNS/2], chip[1][TURNS/2]);
        if (kl > 1e-2 || kl_behind > 1e-2) { printf("  above the limit of 1e-2%s\n", noises ? "" : ": TOO FAR"); good &= noises > 0; }

        // 4. noise
        if (!noises) continue;
        std::vector<std::vector<double>> with(1 + BEHIND);
        std::vector<double> means;
        const auto log_of = [](double d) { return std::log(std::max(d, 1e-12)); };
        model->inside = true;
        for (int n = 0; n < noises; ++n) {
            auto chat = again(*model, kept, text);
            uint64_t step = uint64_t(n + 1) << 32;
            model->watch = [&](const char * name, int layer, const float * v, int width) {
                const auto it = own.find({name, layer});
                ++step;
                if (it == own.end() || it->second == 0) return;
                const double size = it->second;
                const uint64_t seed = step;
                dispatch_apply(size_t(c.rows), DISPATCH_APPLY_AUTO, ^(size_t r) {
                    float * to = const_cast<float *>(v) + r*size_t(width);
                    double all = 0;
                    for (int i = 0; i < width; ++i) all += double(to[i])*to[i];
                    std::minstd_rand luck(uint32_t((seed*1000003 + r*7919)%2147483646 + 1));
                    std::normal_distribution<float> bell(0, float(size*std::sqrt(all/width)));
                    for (int i = 0; i < width; ++i) to[i] += bell(luck);
                });
            };
            const auto s = whole(*chat, false);
            model->watch = nullptr;
            const auto b = take(model->check({{chat.get(), next, BEHIND, true}}), BEHIND);
            double mean = 0;
            for (size_t r = 0; r <= BEHIND; ++r) { with[r].push_back(distance(r ? &b[(r - 1)*words] : s.data(), &clean[r*words], words)); mean += log_of(with[r].back())/(1 + BEHIND); }
            means.push_back(mean);
        }
        model->inside = false;
        printf("  noise of each part's own size, %d times, KL at the last token and the %d behind it. The pieces | the noises' middle and largest:\n  ", noises, BEHIND);
        for (size_t r = 0; r <= BEHIND; ++r) {
            std::sort(with[r].begin(), with[r].end());
            const bool more = away[r] > with[r].back();
            ++places; beyond += more;
            printf(" %.1e | %.1e %.1e%s%s", away[r], with[r][size_t(noises)/2], with[r].back(), more ? " (beyond)" : "", r < BEHIND ? "," : "\n");
        }
        double mine = 0;
        for (const double d : away) mine += log_of(d)/(1 + BEHIND);
        std::sort(means.begin(), means.end());
        sizes.push_back(std::exp(mine - means[means.size()/2]));
        printf("  geometric mean of the 9: pieces %.1e, noises %.1e (%.1e to %.1e), so %.2f times\n", std::exp(mine), std::exp(means[means.size()/2]), std::exp(means.front()), std::exp(means.back()), sizes.back());
    } } }
    if (noises) {
        const double chance = double(places)/(noises + 1);
        std::sort(sizes.begin(), sizes.end());
        const double size = sizes[sizes.size()/2];
        const bool many = beyond > 3 && beyond > 3*chance, large = size > 1.5;
        printf("\nthe pieces are farther away than all %d noises at %d of %d places, by chance it would be %.1f, allowed %.1f%s\n", noises, beyond, places, chance, std::max(3.0, 3*chance), many ? ": TOO MANY" : "");
        printf("over %zu cases they are %.2f times as far as the middle noise (%.2f to %.2f), allowed 1.5%s\n", sizes.size(), size, sizes.front(), sizes.back(), large ? ": TOO MUCH" : "");
        printf("%s\n", many || large ? "A FAULT, or a rounding that always goes the same way" : "the distance is rounding, and the text makes it large");
        good &= !many && !large;
    }
    printf("%s\n", good ? "good" : "NOT GOOD");
    return good ? 0 : 1;
} }
