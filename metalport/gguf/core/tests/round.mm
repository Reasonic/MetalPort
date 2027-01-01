// The round between two checks: does the chip choose, accept and prepare the same as the processor, and how long does it take?
// In metalport/gguf/core: clang++ -std=c++20 -fobjc-arc -O2 -I. tests/round.mm round.mm engine.mm -framework Metal -framework Foundation -framework IOKit -o round
// round chances                   processor only: are the drawn tokens as frequent as they should be?
// round compile FOLDER            processor only: do the kernels compile?
// round check FOLDER [SCORES]     chip and processor side by side. SCORES: int32 rows, int32 words, then rows*words FP32
// round time FOLDER SCORES
#include "round.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <random>
#include <string>
using namespace core;

static std::mt19937_64 g(5);
static int below(int n) { return int(g()%uint64_t(n)); }
struct Scores { int rows = 0, words = 0; std::vector<float> all; const float * row(int i) const { return all.data() + size_t(i)*words; } };

static Scores load(const char * path) {
    Scores s;
    std::ifstream f(path, std::ios::binary);
    int32_t head[2];
    need(bool(f.read((char *) head, 8)) && head[0] > 0 && head[1] > 0, "cannot read the scores");
    s.rows = head[0]; s.words = head[1]; s.all.resize(size_t(s.rows)*s.words);
    need(bool(f.read((char *) s.all.data(), std::streamsize(s.all.size()*4))), "the scores' file is too short");
    return s;
}

// The chances as anybody would write them down, in FP64
static std::vector<double> chances(const float * x, int words, double temperature, int top_k, double top_p, double min_p) {
    std::vector<int> order(words);
    for (int i = 0; i < words; ++i) order[i] = i;
    std::sort(order.begin(), order.end(), [&](int a, int b) { return x[a] > x[b]; });
    const size_t stay = top_k ? std::min(top_k, words) : words;
    std::vector<double> p(words);
    double sum = 0, so_far = 0;
    for (size_t i = 0; i < stay; ++i) sum += p[order[i]] = exp((x[order[i]] - x[order[0]])/temperature);
    size_t last = stay;
    for (size_t i = 0; i < stay; ++i) if ((so_far += p[order[i]]) >= top_p*sum) { last = i + 1; break; }
    while (last > 1 && p[order[last - 1]] < min_p) --last;
    sum = 0;
    for (size_t i = 0; i < size_t(words); ++i) { if (i >= last) p[order[i]] = 0; sum += p[order[i]]; }
    for (auto & q : p) q /= sum;
    return p;
}

static int test_chances() {
    constexpr int WORDS = 60, DRAWS = 200000;
    int bad = 0;
    std::normal_distribution<float> n(0, 1);
    std::vector<float> x(WORDS);
    for (auto & v : x) v = n(g);
    struct Case { double t; int k; double p, m; };
    for (const Case & s : {Case{1, 0, 1, 0}, Case{0.7, 0, 1, 0}, Case{1, 40, 0.95, 0}, Case{1.5, 20, 1, 0}, Case{1, 0, 0.5, 0}, Case{1, 0, 1, 0.2}, Case{0.3, 5, 0.9, 0.05}}) {
        const auto p = chances(x.data(), WORDS, s.t, s.k, s.p, s.m);
        const auto w = wish(WORDS, s.t, s.k, s.p, s.m, 42, {});
        std::vector<int> seen(WORDS);
        for (int i = 0; i < DRAWS; ++i) ++seen[size_t(choose(x.data(), w, uint(i)))];
        double chi = 0, rest = 0, rest_seen = 0;
        int parts = 0, forbidden = 0;
        for (size_t i = 0; i < WORDS; ++i) {
            if (p[i] == 0) { forbidden += seen[i]; continue; }
            if (p[i]*DRAWS < 10) { rest += p[i]*DRAWS; rest_seen += seen[i]; continue; }
            chi += pow(seen[i] - p[i]*DRAWS, 2)/(p[i]*DRAWS); ++parts;
        }
        if (rest > 1) { chi += pow(rest_seen - rest, 2)/rest; ++parts; }
        const double most = parts - 1 + 4*sqrt(2.0*(parts - 1)) + 4;
        printf("temperature %.1f, top_k %d, top_p %.2f, min_p %.2f: %d groups of tokens, chi-square %.1f (at most %.1f), %d forbidden ones\n", s.t, s.k, s.p, s.m, parts, chi, most, forbidden);
        bad += chi > most || forbidden || parts < 3;
    }
    return bad;
}

struct Bench {
    Engine e;
    Chooser chooser;
    Span scores, lines, wish, chain, record, next, next_lines, check, table;
    int words;
    Bench(const char * folder, int n) : e({folder}), chooser(e, n), words(n) {
        for (auto * s : {&lines, &wish, &chain, &record, &next, &next_lines, &check, &table}) s->buffer = e.room(16384);
        scores.buffer = e.room(size_t(ROWS)*n*4);
    }
    template<class T> T & at(Span s) { return *(T *) ((char *) s.buffer.contents + s.at); }
    double run(int rows, std::function<void(Encoder &)> steps) {
        @autoreleasepool {
            id<MTLCommandBuffer> cb = [e.queue commandBuffer];
            Encoder en;
            en.engine = &e;
            en.enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            en.checks = check; en.counts[0] = en.counts[1] = rows;      // the whole check and its only chat
            en.chat(-1);
            steps(en);
            [en.enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            need(!cb.error, "the chip reports an error");
            return cb.GPUEndTime - cb.GPUStartTime;
        }
    }
    double round(int rows) {
        return run(rows, [&](Encoder & en) { chooser.encode(en, at<Wish>(wish), rows, scores, lines, wish, chain, record, next, next_lines); });
    }
};

// One round on both. Returns 1 if anything differs
static int compare(Bench & b, const Wish & w, int rows, uint32_t first, int left, const char * what) {
    auto * lines = &b.at<Line>(b.lines);
    const float * scores = &b.at<float>(b.scores);
    b.at<Wish>(b.wish) = w;
    b.at<Check>(b.check) = Check{uint(rows), first, first, 1, 1, 1, 0, 0};
    b.at<Chain>(b.chain) = Chain{7, uint(left), 0, first, 0, {}};
    std::vector<int> wanted(static_cast<size_t>(rows));
    lines[0] = Line{1, 0, 0, 1};
    for (int i = 0; i < rows; ++i) {
        if (i) {
            const uint parent = uint(below(4) ? i - 1 : below(i));
            uint token = uint(below(5) ? wanted[parent] : below(b.words));
            for (int j = 1; j < i; ++j) if (lines[j].parent == parent && lines[j].token == token) token = uint(below(b.words));
            lines[i] = Line{token, lines[parent].depth + 1, parent, lines[parent].sees | 1u << i};
        }
        wanted[size_t(i)] = choose(scores + size_t(i)*b.words, w, first + lines[i].depth + 1);
    }
    std::vector<int> tokens, path;
    uint done = 0;
    for (int row = 0; row >= 0 && !done;) {
        const int t = wanted[size_t(row)];
        if (t < 0) { done = ROUND_FAULT; break; }
        tokens.push_back(t); path.push_back(row);
        for (uint i = 0; i < w.ends; ++i) if (int(w.end[i]) == t) done = ROUND_END;
        if (int(tokens.size()) == left && !done) done = ROUND_LIMIT;
        int child = -1;
        for (int j = row + 1; j < rows && child < 0; ++j) if (int(lines[j].parent) == row && int(lines[j].token) == t) child = j;
        row = child;
    }
    b.round(rows);
    const auto & r = b.at<Record>(b.record);
    const auto & n = b.at<Check>(b.next);
    const auto & c = b.at<Chain>(b.chain);
    const uint kept = uint(tokens.size());
    bool good = r.number == 8 && c.number == 8 && r.kept == kept && r.done == done && r.rows == uint(rows) && c.done == done && c.left == uint(left) - kept;
    for (uint i = 0; good && i < kept; ++i) good = int(r.tokens[i]) == tokens[i] && r.path[i] == uint(path[i]);
    good = good && n.stored == first + kept && n.first == first + kept && n.kept == kept && n.turn == 0 && n.open == 1 && n.rows == (done ? 0u : 1u);
    if (kept) good = good && b.at<Line>(b.next_lines).token == uint(tokens.back()) && int(c.next) == tokens.back();
    if (!good) printf("DIFFERENT (%s, %d rows): kept %u instead of %u, done %u instead of %u, first token %d instead of %d\n", what, rows, r.kept, kept, r.done, done, int(r.tokens[0]), tokens.empty() ? -1 : tokens[0]);
    return !good;
}

struct Setting { const char * name; double t; int k; double p, m; };
static const Setting settings[] = {{"greedy", 0, 0, 1, 0}, {"temperature 1", 1, 0, 1, 0}, {"Muse's own (1, 64, 0.95)", 1, 64, 0.95, 0}, {"0.7, top_k 1", 0.7, 1, 1, 0}, {"0.6, top_p 0.9", 0.6, 0, 0.9, 0}, {"2, top_p 0.999", 2, 0, 0.999, 0},
    {"1, min_p 0.05", 1, 0, 1, 0.05}, {"100, top_k 5000", 100, 5000, 1, 0}, {"0.01, all", 0.01, 100, 0.8, 0.02}};

static int check_settle(Bench & b) {
    constexpr size_t BLOCK = 256, BYTES = 256, PARTS = 4, LAYERS = 3, BLOCKS = 3, SIZE = BLOCK*BYTES*PARTS*LAYERS;
    id<MTLBuffer> room[BLOCKS];
    for (auto & x : room) x = b.e.room(SIZE);
    int bad = 0;
    for (int turn = 0; turn < 60; ++turn) {
        std::vector<uint8_t> want[BLOCKS];
        for (size_t i = 0; i < BLOCKS; ++i) {
            auto * p = (uint64_t *) room[i].contents;
            for (size_t j = 0; j < SIZE/8; ++j) p[j] = g();
            want[i].assign((uint8_t *) p, (uint8_t *) p + SIZE);
            (&b.at<uint64_t>(b.table))[i] = room[i].gpuAddress;
        }
        const uint stored = uint(turn%3 ? 240 + below(16) : below(700));
        auto & r = b.at<Record>(b.record);
        r = {}; b.at<Check>(b.check) = Check{16, stored, stored, 1, 0, 1, 0, 0};
        for (uint row = 0; row < 16; ++row) if (!row || below(3)) r.path[r.kept++] = row;
        for (size_t s = 0; s < LAYERS*PARTS; ++s) for (size_t i = 0; i < r.kept; ++i) {
            const size_t from = stored + r.path[i], to = stored + i;
            memcpy(&want[to/BLOCK][(s*BLOCK + to%BLOCK)*BYTES], (uint8_t *) room[from/BLOCK].contents + (s*BLOCK + from%BLOCK)*BYTES, BYTES);
        }
        b.run(16, [&](Encoder & en) {
            for (id<MTLBuffer> x : room) [en.enc useResource:x usage:MTLResourceUsageRead | MTLResourceUsageWrite];
            en.step("round.settle", "round_settle", {b.record, b.table}, MTLSizeMake(PARTS, LAYERS, 1), MTLSizeMake(1, 1, 1), Settle{BLOCK, BYTES});
        });
        for (size_t i = 0; i < BLOCKS; ++i) bad += memcmp(want[i].data(), room[i].contents, SIZE) != 0;
    }
    printf("keys and values moved together: %d of 180 blocks different\n", bad);
    return bad;
}

static int check(const char * folder, const char * path) {
    int bad = 0, rounds = 0;
    {   // made up scores: everything that can go wrong
        constexpr int WORDS = 40000;
        Bench b(folder, WORDS);
        auto * x = &b.at<float>(b.scores);
        std::normal_distribution<float> n(0, 4);
        const char * names[] = {"normal", "few values", "all equal", "most impossible", "very far apart", "very close", "not a number", "all impossible or infinite"};
        for (int turn = 0; turn < 8*3*int(std::size(settings)); ++turn) {
            const int rows = 1 + below(16), kind = turn%8;
            for (size_t i = 0; i < size_t(rows)*WORDS; ++i) x[i] = kind == 1 ? float(below(6)) : kind == 2 ? 1.5f : kind == 3 && below(50) ? -INFINITY : kind == 4 ? n(g)*400 : kind == 5 ? n(g)*1e-3f : n(g);
            if (kind == 6) x[size_t(below(rows))*WORDS + size_t(below(WORDS))] = NAN;
            if (kind == 7) { const int row = below(rows); if (turn & 8) x[size_t(row)*WORDS + WORDS - 1] = INFINITY; else std::fill_n(x + size_t(row)*WORDS, WORDS, -INFINITY); }
            const Setting & s = settings[size_t(turn/8)%std::size(settings)];
            bad += compare(b, wish(WORDS, s.t, s.k, s.p, s.m, g(), {}), rows, uint(below(100000)), 1 + below(40), names[kind]); ++rounds;
        }
        for (size_t i = 0; i < size_t(16)*WORDS; ++i) x[i] = n(g);
        for (int turn = 0; turn < 30; ++turn) {
            auto w = wish(WORDS, 0, 0, 1, 0, 0, {5});
            w.end[1] = uint(choose(x + size_t(below(8))*WORDS, w, 0)); w.ends = 2;
            bad += compare(b, w, 8, 100, 100, "an end"); ++rounds;
        }
        // stopped from outside, and a round after that
        b.at<Wish>(b.wish).halt = 1;
        b.at<Chain>(b.chain) = Chain{1, 50, 0, 100, 3, {}};
        for (uint i = 0; i < 2; ++i) {
            b.round(8);
            const auto & r = b.at<Record>(b.record);
            const bool good = r.done == ROUND_HALT && !r.kept && !b.at<Check>(b.next).rows && b.at<Check>(b.next).stored == 100 && b.at<Chain>(b.chain).left == 50 && r.number == i + 2;
            if (!good) { ++bad; puts("DIFFERENT: an answer stopped from outside"); }
        }
        printf("made up scores: %d rounds, %d different\n", rounds, bad);
        bad += check_settle(b);
    }
    if (!path) return bad;
    const Scores s = load(path);
    Bench b(folder, s.words);
    int wrong = 0;
    rounds = 0;
    for (const Setting & set : settings) for (int from = 0; from < s.rows; from += 16) {
        const int rows = std::min(16, s.rows - from);
        memcpy(b.scores.buffer.contents, s.row(from), size_t(rows)*s.words*4);
        wrong += compare(b, wish(s.words, set.t, set.k, set.p, set.m, g(), {200001, 200008}), rows, uint(from), 1000, set.name); ++rounds;
    }
    printf("recorded scores, %d rows of %d: %d rounds, %d different\n", s.rows, s.words, rounds, wrong);
    return bad + wrong;
}

static void time(const char * folder, const char * path) {
    const Scores s = load(path);
    Bench b(folder, s.words);
    printf("%s, time on the chip, middle of 30 rounds in turns\n", b.e.chip.device.name.UTF8String);
    std::map<std::pair<int, int>, std::vector<double>> all;
    for (int turn = 0; turn < 31; ++turn) for (int rows : {1, 2, 4, 8, 16}) for (int k = 0; k < 3; ++k) {
        memcpy(b.scores.buffer.contents, s.row(below(s.rows - rows + 1)), size_t(rows)*s.words*4);
        for (int i = 0; i < rows; ++i) (&b.at<Line>(b.lines))[i] = Line{0, uint(i), i ? uint(i) - 1 : 0, 0};
        b.at<Wish>(b.wish) = wish(s.words, settings[k].t, settings[k].k, settings[k].p, settings[k].m, g(), {});
        b.at<Check>(b.check) = Check{uint(rows), 100, 100, 1, 0, 1, 0, 0};
        b.at<Chain>(b.chain) = Chain{0, 1000, 0, 100, 0, {}};
        const double t = b.round(rows);
        if (turn) all[{k, rows}].push_back(t);
    }
    for (auto & [key, t] : all) { std::sort(t.begin(), t.end()); printf("  %-26s %2d rows  %7.3f ms  (%.3f to %.3f)\n", settings[key.first].name, key.second, t[15]*1e3, t[0]*1e3, t[29]*1e3); }
}

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    const std::string what = argc > 1 ? argv[1] : "";
    int bad = 0;
    if (what == "chances") bad = test_chances();
    else if (what == "compile" && argc > 2) {
        Engine e({argv[2]});
        for (const char * f : {"round_best", "round_top", "round_bins", "round_cut", "round_draw", "round_accept", "round_settle"}) {
            if (!e.where.count(f)) { printf("%s is missing\n", f); ++bad; continue; }
            const auto p = e.pipeline(f, 1);
            printf("%-14s at most %lu threads, %lu bytes for a group\n", f, (unsigned long) p.maxTotalThreadsPerThreadgroup, (unsigned long) p.staticThreadgroupMemoryLength);
        }
    }
    else if (what == "check" && argc > 2) bad = check(argv[2], argc > 3 ? argv[3] : nullptr);
    else if (what == "time" && argc > 3) time(argv[2], argv[3]);
    else { puts("round chances | compile FOLDER | check FOLDER [SCORES] | time FOLDER SCORES"); return 1; }
    puts(bad ? "NOT good" : "good");
    return bad != 0;
}
