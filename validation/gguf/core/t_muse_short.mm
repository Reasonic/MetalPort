// t_muse_short CORE_FOLDER MODEL.gguf TEXT STORED:NEW...: a short prompt read in one piece against the same prompt in checks of up to 16 rows.
// TEXT: a file of t_core_values, "NAME.tokens". For each pair a chat first gets STORED tokens, by checks, then NEW ones both ways.
// Values: the last token's scores, and those of a check of 8 rows behind it, which looks at the keys and values that the prompt left.
// Times in turns, REPEATS=9 each (the first 2 don't count): with the wait for the scores, and on the chip. CORE_PARTS=1 shows the parts of both instead.
#include "model.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <unistd.h>

using namespace core;
static double now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
struct Mark { int stored, kept, turn; };
static Mark mark(const Chat & c) { return {c.stored, c.kept, c.turn}; }
static void back(Chat & c, const Mark & m) { c.stored = m.stored; c.kept = m.kept; c.turn = m.turn; }
// KL of two rows of scores, and whether the best token is the same
static std::pair<double, bool> far(const float * is, const float * should, size_t n) {
    double most[2] = {-INFINITY, -INFINITY}, sum[2] = {}, kl = 0; size_t best[2] = {};
    const float * v[2] = {is, should};
    for (int k = 0; k < 2; ++k) { for (size_t i = 0; i < n; ++i) { if (!std::isfinite(v[k][i])) return {INFINITY, false}; if (v[k][i] > most[k]) { most[k] = v[k][i]; best[k] = i; } } for (size_t i = 0; i < n; ++i) sum[k] += std::exp(v[k][i] - most[k]); }
    for (size_t i = 0; i < n; ++i) { const double p = should[i] - most[1] - std::log(sum[1]), q = is[i] - most[0] - std::log(sum[0]); kl += std::exp(p)*(p - q); }
    return {kl, best[0] == best[1]};
}
int main(int argc, char ** argv) { @autoreleasepool {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    need(argc > 4, "usage: t_muse_short CORE_FOLDER MODEL.gguf TEXT STORED:NEW...");
    std::ifstream f(std::string(argv[3]) + ".tokens", std::ios::binary);
    std::vector<char> raw((std::istreambuf_iterator<char>(f)), {});
    const auto * all = (const int32_t *) raw.data();
    need(raw.size() > 8, "no text");
    const int32_t * text = all + 2 + all[1]; const int words = int(raw.size()/4) - 2 - all[1];
    Engine engine({argv[1]});
    auto model = open_model(engine, argv[2], 4096, false);
    const int most = model->most; const size_t size = size_t(model->vocabulary()); bool good = true;
    printf("pieces of up to %d rows:%s\nchecks:%s\n", most, model->used(28).c_str(), model->used(16).c_str());
    need(most > ROWS, "no way for more than 16 rows");
    const int repeats = getenv("REPEATS") ? atoi(getenv("REPEATS")) : 9;
    for (int i = 4; i < argc; ++i) {
        int stored = 0, fresh = 0;
        need(sscanf(argv[i], "%d:%d", &stored, &fresh) == 2 && fresh > 0 && stored + fresh + 8 <= words, "STORED:NEW");
        auto chat = model->chat();
        model->most = ROWS;
        if (stored) model->read(*chat, text, stored);
        const Mark here = mark(*chat);
        std::vector<float> last[2], behind[2]; std::vector<double> total[3], chip[3];
        const std::vector<int> ways = fresh > most ? std::vector<int>{0, 1, 2} : std::vector<int>{0, 1};
        auto read = [&](int way) -> const float * {        // 0: checks, 1: pieces, 2: pieces that are as long as possible, if that is another way to divide them
            model->most = way ? most : ROWS; double on = 0; const double began = now(); const float * s = nullptr;
            for (int at = 0, n; at < fresh; at += n) { n = way == 2 ? std::min(fresh - at, most) : model->piece(fresh - at, chat->stored); model->start(*chat, text + stored + at, n); s = model->finish(); on += model->times.chip; }
            total[way].push_back(now() - began); chip[way].push_back(on);
            return s;
        };
        for (int way : {0, 1}) {
            const float * s = read(way); last[way].assign(s, s + size);
            s = model->check({{chat.get(), text + stored + fresh, 8, true}}); behind[way].assign(s, s + 8*size);
            back(*chat, here);
        }
        const auto a = far(last[1].data(), last[0].data(), size); double kl = 0; int same = 0;
        for (int r = 0; r < 8; ++r) { const auto b = far(behind[1].data() + r*size, behind[0].data() + r*size, size); kl = std::max(kl, b.first); same += b.second; }
        const bool ok = a.first < 1e-2 && kl < 1e-2; good = good && ok;
        printf("%4d tokens after %4d: last token's best %s, KL %.1e; 8 rows behind it: %d of 8 the same, KL %.1e%s\n", fresh, stored, a.second ? "the same" : "ANOTHER", a.first, same, kl, ok ? "" : "  TOO FAR");
        for (int way : {0, 1}) { total[way].clear(); chip[way].clear(); }
        if (engine.stamps) { for (int way : {0, 1}) { read(way); back(*chat, here); engine.times.clear(); for (int k = 0; k < 3; ++k) { read(way); back(*chat, here); } printf("  %s\n", way ? "one piece" : "checks"); engine.report(3); } continue; }
        for (int k = 0; k < repeats; ++k) for (size_t i = 0; i < ways.size(); ++i) { read(ways[k%2 ? ways.size() - 1 - i : i]); back(*chat, here); }
        double mid[3];
        for (int way : ways) { auto show = [](std::vector<double> & v) { v.erase(v.begin(), v.begin() + 2); std::sort(v.begin(), v.end()); return v[v.size()/2]; };
            mid[way] = show(total[way]); const double on = show(chip[way]); printf("    %-10s %7.1f ms (%.1f to %.1f), on the chip %.1f\n", way == 2 ? "256 first" : !way ? "checks" : fresh > most ? "pieces" : "one piece", mid[way], total[way][0], total[way].back(), on); }
        printf("    %+.1f%%\n", 100*(mid[1]/mid[0] - 1));
    }
    printf("%s\n", good ? "good" : "NOT GOOD");
    return good ? 0 : 1;
} }
