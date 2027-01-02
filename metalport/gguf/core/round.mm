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

// A token's noise is at most this, by its random number r alone: -ln(u) is at least (r + 1/2)/2^32, and r at least 2^(31 - its leading zeros). A little more, as the noise is rounded
static inline int most_noise(uint r) { return int((clz(r) + 1)*11629080u) + 64; }       // 11629080: ln 2 with 24 bits

// The gap at which the sum of `weight(gap)`, from the smallest gap on, reaches `wanted`. Only the gaps of one class, a nat wide, are sorted
template<class W> static uint gap_at(const uint * gap, int words, uint64_t wanted, uint most, W weight) {
    constexpr uint CLASSES = ROUND_GAPS >> 20;
    std::vector<uint64_t> sum(CLASSES);
    for (int i = 0; i < words; ++i) if (gap[i] <= most) sum[gap[i] >> 20] += weight(gap[i]);
    uint c = 0;
    uint64_t before = 0;
    while (c < CLASSES && before + sum[c] < wanted) before += sum[c++];
    std::vector<uint> few;
    for (int i = 0; i < words; ++i) if (gap[i] <= most && gap[i] >> 20 == c) few.push_back(gap[i]);
    std::sort(few.begin(), few.end());
    for (uint g : few) if ((before += weight(g)) >= wanted) return g;
    return most;
}

// The same as drawing among allowed(), but the words are not sorted, and noise is only calculated for those that can still win
int choose(const float * scores, const Wish & w, uint32_t place) {
    const int words = int(w.words);
    int high = int(0x80000000), low = 0x7fffffff;
    for (int i = 0; i < words; ++i) { const int value = round_order(scores[i]); high = std::max(high, value); low = std::min(low, value); }
    if (low == int(0x80000000) || high == 0x7f800000 || high == -0x7f800000) return -1;       // no number, infinite, or none that can be chosen
    int best = 0;
    while (round_order(scores[best]) != high) ++best;
    if (!w.cold) return best;

    thread_local std::vector<uint> gaps;
    gaps.resize(size_t(words));
    uint * const gap = gaps.data();
    const int peak = round_fixed(scores[best]);
    for (int i = 0; i < words; ++i) gap[i] = round_gap(peak, int(std::clamp(scores[i], -2000.0f, 2000.0f)*1048576.0f));       // round_fixed(scores[i]), several words at once
    uint last = ROUND_GAPS;                     // the largest gap that stays
    if (w.top_k) last = gap_at(gap, words, w.top_k, last, [](uint) { return uint64_t(1); });
    if (w.top_p) {
        const auto share = [](uint g) { return uint64_t(round_share(round_behind(g, 65536))); };
        uint64_t whole = 0;
        for (int i = 0; i < words; ++i) if (gap[i] <= last) whole += share(gap[i]);
        last = gap_at(gap, words, uint64_t(((unsigned __int128) whole*w.top_p + 0xffffff) >> 24), last, share);
    }
    last = std::min(last, w.farthest);

    int value = round_luck(0, uint(best), place, w.seed[0], w.seed[1]), winner = best;
    const int noisiest = most_noise(0);
    for (int i = 0; i < words; i += 4) {        // four words share their random numbers
        uint far[4];
        bool any = false;
        const int n = std::min(4, words - i);
        for (int j = 0; j < n; ++j) {
            far[j] = gap[i + j] <= last ? round_behind(gap[i + j], w.cold) : ROUND_FAR;
            any |= far[j] != ROUND_FAR && noisiest - int(far[j]) >= value;
        }
        if (!any) continue;
        const uint4 r = round_random(uint4{uint(i) >> 2, place, 0, 0}, w.seed[0], w.seed[1]);
        for (int j = 0; j < n; ++j) {
            if (far[j] == ROUND_FAR || most_noise(r[uint(j)]) - int(far[j]) < value || round_never(scores[i + j])) continue;
            const int luck = round_noise(r[uint(j)]) - int(far[j]);
            if (luck > value || (luck == value && i + j < winner)) { value = luck; winner = i + j; }
        }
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
void blank(Encoder & e, Span table, int layers, int stretches, const Blank & how) {
    if (!layers || fault("blank") || (how.what == BLANK_FRONT && fault("front"))) return;
    const int rows = e.rows, round = e.round;
    e.rows = e.round = 1;                               // one pipeline for all numbers of rows
    e.step("zeros", "round_blank", {table}, MTLSizeMake(size_t(stretches), size_t(layers), 1), MTLSizeMake(32, 1, 1), how);
    e.rows = rows; e.round = round;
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
