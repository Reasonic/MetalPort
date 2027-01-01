// The quick choice on the processor against a plain one that draws among allowed(), and its time. Processor only, one thread.
// In metalport/gguf/core: clang++ -std=c++20 -fobjc-arc -O2 -I. tests/choose.mm round.mm engine.mm resident.mm -framework Metal -framework Foundation -framework IOKit -o choose
// choose [ROWS]        ROWS=3000 rows of made-up scores with 1 to 5,000 words, then times with 202,048 words
#include "round.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <random>
using namespace core;

static std::mt19937_64 g(11);
static int below(int n) { return int(g()%uint64_t(n)); }
static int plain(const float * scores, const Wish & w, uint32_t place) {
    const auto all = allowed(scores, w);
    if (all.size() == 1) return int(all[0].token);
    int value = ROUND_NOBODY, winner = -1;
    for (const auto & one : all) {
        const int luck = round_luck(one.far, one.token, place, w.seed[0], w.seed[1]);
        if (luck > value || (luck == value && int(one.token) < winner)) { value = luck; winner = int(one.token); }
    }
    return winner;
}
static void fill(std::vector<float> & x, int kind) {
    std::normal_distribution<float> nd;
    const float wide = std::exp(nd(g)*1.5f);
    for (auto & v : x) v = kind == 1 ? float(below(6)) : kind == 2 ? 3.0f : nd(g)*wide;         // 1: ties, 2: all the same
    if (kind == 3) for (int i = 0; i < 5; ++i) x[size_t(below(int(x.size())))] += 15;             // a few far in front
    if (kind == 4) for (auto & v : x) if (below(3)) v = -INFINITY;
    if (kind == 5) for (auto & v : x) v *= 900;                                                   // beyond the end of the whole numbers
    if (kind == 6) x[size_t(below(int(x.size())))] = below(3) ? below(2) ? NAN : INFINITY : -INFINITY;
    if (kind == 7) for (auto & v : x) v = -INFINITY;
}
static Wish some(int words) {
    const double heat[] = {0, 0.01, 0.3, 0.7, 1, 1.5, 5, 1000}, share[] = {1, 1, 0.95, 0.5, 0.01, 0.9999999};
    const int few[] = {0, 0, 1, 2, 20, 64, 1000};
    return wish(words, heat[below(8)], few[below(7)], share[below(6)], below(3) ? 0 : below(2) ? 0.05 : 1e-6, g(), {});
}
int main(int argc, char ** argv) {
    const int rows = argc > 1 ? atoi(argv[1]) : 3000;
    int wrong = 0, loose = 0;
    for (int i = 0; i < rows; ++i) {
        std::vector<float> x(size_t(below(4) ? 1 + below(5000) : 1 + below(9)));
        fill(x, i%8);
        const Wish w = some(int(x.size()));
        for (uint32_t place = 0; place < 5; ++place) {
            const int a = choose(x.data(), w, place), b = plain(x.data(), w, place);
            if (a != b && ++wrong < 6) printf("kind %d, %zu words, cold %u top_k %u top_p %u farthest %u: %d, should be %d\n", i%8, x.size(), w.cold, w.top_k, w.top_p, w.farthest, a, b);
        }
    }
    // The bound that lets most words go without noise (most_noise in round.mm) has to hold for every random number
    for (int i = 0; i < 2000000; ++i) { const uint r = i < 1000 ? uint(i) : uint(g() >> 32) >> below(32); loose += round_noise(r) > int((clz(r) + 1)*11629080u) + 64; }
    printf("%d rows, 5 places each: %d other choices. The bound of the noise fails %d times\n", rows, wrong, loose);
    std::vector<float> x(202048);
    const std::pair<const char *, Wish> wishes[] = {{"greedy", wish(202048, 0, 0, 1, 0, 1, {})}, {"0.7", wish(202048, 0.7, 0, 1, 0, 1, {})}, {"1, top_k 64, top_p 0.95", wish(202048, 1, 64, 0.95, 0, 1, {})}, {"1, top_p 0.95", wish(202048, 1, 0, 0.95, 0, 1, {})}};
    for (int kind : {0, 3}) {
        fill(x, kind);
        for (auto & v : x) v = 20*std::tanh(v/20);      // as Muse's scores end
        for (const auto & [name, w] : wishes) {
            std::vector<double> ms[2];
            for (int i = 0; i < 9; ++i) for (int slow = 0; slow < (i < 3 ? 2 : 1); ++slow) {
                const auto at = std::chrono::steady_clock::now();
                static volatile int keep; keep = slow ? plain(x.data(), w, uint32_t(i)) : choose(x.data(), w, uint32_t(i)); (void) keep;
                ms[slow].push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - at).count());
            }
            for (auto & m : ms) std::sort(m.begin(), m.end());
            printf("%s scores, temperature %-26s %7.3f ms (%.3f to %.3f), plain %7.2f ms\n", kind ? "pointed" : "flat   ", name, ms[0][4], ms[0][0], ms[0][8], ms[1][1]);
        }
    }
    return wrong || loose;
}
