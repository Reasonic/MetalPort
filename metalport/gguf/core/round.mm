#include "round.h"
#include <algorithm>
#include <cmath>

namespace core {

Wish wish(int words, double temperature, int top_k, double top_p, double min_p, uint64_t seed, const std::vector<int> & ends) {
    Wish w{};
    need(words > 0 && temperature >= 0 && top_k >= 0 && top_p > 0 && top_p <= 1 && min_p >= 0 && min_p <= 1 && ends.size() <= std::size(w.end), "sampling settings");
    w.words = uint(words);
    w.cold = temperature > 0 ? uint(std::clamp(std::round(65536/temperature), 1.0, 4294967295.0)) : 0;
    w.top_k = top_k < words ? uint(top_k) : 0;
    w.top_p = top_p < 1 ? std::max(1u, uint(std::round(top_p*16777216))) : 0;
    w.farthest = min_p > 0 ? uint(std::min(double(ROUND_GAPS), -std::log(min_p)*1048576)) : ROUND_GAPS;
    w.seed[0] = uint(seed); w.seed[1] = uint(seed >> 32);
    for (int token : ends) w.end[w.ends++] = uint(token);
    return w;
}

std::vector<Allowed> allowed(const float * scores, const Wish & w) {
    int best = 0;
    for (uint i = 0; i < w.words; ++i) {
        const int value = round_order(scores[i]);
        if (value == int(0x80000000) || value == 0x7f800000) return {};
        if (scores[i] > scores[best]) best = int(i);
    }
    if (round_never(scores[best])) return {};
    if (!w.cold) return {{uint(best), 0, 0}};
    const int peak = round_fixed(scores[best]);
    std::vector<Allowed> all;
    for (uint i = 0; i < w.words; ++i) { const uint gap = round_gap(peak, round_fixed(scores[i])); all.push_back({i, gap, round_behind(gap, w.cold)}); }
    std::sort(all.begin(), all.end(), [](const Allowed & a, const Allowed & b) { return a.gap < b.gap; });
    auto cut = [&](size_t last) { size_t end = last + 1; while (end < all.size() && all[end].gap == all[last].gap) ++end; all.resize(end); };     // equals stay
    if (w.top_k && all.size() > w.top_k) cut(w.top_k - 1);
    if (w.top_p) {
        unsigned __int128 whole = 0;
        for (const auto & one : all) whole += round_share(round_behind(one.gap, 65536));
        const uint64_t wanted = uint64_t((whole*w.top_p + 0xffffff) >> 24);
        uint64_t sum = 0;
        for (size_t i = 0; i < all.size(); ++i) if ((sum += round_share(round_behind(all[i].gap, 65536))) >= wanted) { cut(i); break; }
    }
    std::erase_if(all, [&](const Allowed & one) { return one.gap > w.farthest || one.far == ROUND_FAR || round_never(scores[one.token]); });
    return all;
}

int choose(const float * scores, const Wish & w, uint32_t place) {
    const auto all = allowed(scores, w);
    if (all.size() == 1) return int(all[0].token);
    int value = ROUND_NOBODY, winner = -1;
    for (const auto & one : all) {
        const int luck = round_luck(one.far, one.token, place, w.seed[0], w.seed[1]);
        if (luck > value || (luck == value && int(one.token) < winner)) { value = luck; winner = int(one.token); }
    }
    return winner;
}

Chooser::Chooser(Engine & engine, int words) {
    const size_t chunks = size_t(words + ROUND_CHUNK - 1)/ROUND_CHUNK;
    size_t at = 0;
    const std::pair<Span *, size_t> all[] = {{&picks, ROWS*chunks*sizeof(Pick)}, {&cuts, ROWS*sizeof(Cut)}, {&bins, ROWS*ROUND_BINS*6*4}};
    for (auto & [s, n] : all) { s->at = at; at += (n + 255)/256*256; }
    id<MTLBuffer> b = engine.room(at);
    for (auto & [s, n] : all) s->buffer = b;
}
void Chooser::clean() { memset((char *) bins.buffer.contents + bins.at, 0, ROWS*ROUND_BINS*6*4); }

void Chooser::encode(Encoder & e, const Wish & w, int rows, Span scores, Span lines, Span wish, Span chain, Span record, Span next, Span next_lines) const {
    const auto each = MTLSizeMake(size_t(rows), 1, 1), one = MTLSizeMake(1, 1, 1), threads = MTLSizeMake(256, 1, 1);
    const auto chunks = MTLSizeMake((w.words + ROUND_CHUNK - 1)/ROUND_CHUNK, size_t(rows), 1);
    e.step("round.best", "round_best", {scores, wish, picks}, chunks, threads);
    e.wait();
    if (w.cold) {
        e.step("round.top", "round_top", {picks, wish, cuts}, each, one);
        e.wait();
        for (uint by_share : {0u, 1u}) {
            if (!(by_share ? w.top_p : w.top_k)) continue;
            for (const Pass & pass : {Pass{20, 10, by_share}, Pass{10, 10, by_share}, Pass{0, 10, by_share}}) {
                e.step("round.bins", "round_bins", {scores, wish, cuts, bins}, chunks, threads, pass);
                e.wait();
                e.step("round.cut", "round_cut", {wish, cuts, bins}, each, one, pass);
                e.wait();
            }
        }
        e.step("round.draw", "round_draw", {scores, wish, cuts, lines, picks}, chunks, threads);
        e.wait();
    }
    e.step("round.accept", "round_accept", {lines, picks, wish, chain, record, next, next_lines}, one, one);
}

}  // namespace core
