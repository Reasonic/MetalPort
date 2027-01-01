// Whole answers on the chip, with rounds sent ahead, against one token at a time on the processor. The model is made up (made_up/model.metal).
// In metalport/gguf/core: clang++ -std=c++20 -fobjc-arc -O2 -I. tests/rounds.mm rounds.mm round.mm engine.mm -framework Metal -framework Foundation -framework IOKit -o rounds
// rounds compile|check CORE MADE_UP        the two folders with the kernels
#include "rounds.h"
#include <cstdio>
#include <random>
#include <string>
using namespace core;

static constexpr uint WORDS = 3000;
static constexpr size_t LAYERS = 2, PARTS = 2, BLOCK = 256, BYTES = 32, BLOCKS = 8;
static uint hash(uint a, uint b) { a ^= b*0x9E3779B1u; a ^= a >> 15; a *= 0x85EBCA77u; a ^= a >> 13; a *= 0xC2B2AE3Du; return a ^ a >> 16; }
static uint likely(uint h) { return hash(h, 12345)%WORDS; }
static std::mt19937 g(3);
static uint below(uint n) { return uint(g()%n); }

static std::vector<float> scores_of(const std::vector<uint> & text) {
    std::vector<float> x(WORDS);
    const size_t n = text.size();
    const uint h = hash(hash(hash(text[n - 1], n > 1 ? text[n - 2] : 0), n > 2 ? text[n - 3] : 0), uint(n - 1));
    for (uint i = 0; i < WORDS; ++i) x[i] = float(hash(h, i) >> 20)*(6.0f/4096) + (i == likely(h) ? 6 : 0);
    return x;
}

// The answer, one token at a time. text: with the last known token
static std::vector<uint> answer(std::vector<uint> text, const Wish & w, int left, uint & done) {
    std::vector<uint> out;
    for (done = 0; !done;) {
        const uint t = uint(choose(scores_of(text).data(), w, uint(text.size())));
        text.push_back(t); out.push_back(t);
        for (uint i = 0; i < w.ends; ++i) if (w.end[i] == t) done = ROUND_END;
        if (int(out.size()) == left && !done) done = ROUND_LIMIT;
    }
    return out;
}

static int check(Engine & e) {
    Span scores{e.room(ROWS*WORDS*4), 0}, tables{e.room(CHATS*BLOCKS*8), 0};
    std::vector<id<MTLResource>> blocks;
    for (size_t i = 0; i < CHATS*BLOCKS; ++i) { id<MTLBuffer> b = e.room(LAYERS*PARTS*BLOCK*BYTES); blocks.push_back(b); ((uint64_t *) tables.buffer.contents)[i] = b.gpuAddress; }
    int chats = 0, each = 0;
    const auto one = MTLSizeMake(1, 1, 1);
    auto use = [&](Encoder & en) { [en.enc useResources:blocks.data() count:blocks.size() usage:MTLResourceUsageRead | MTLResourceUsageWrite]; };
    Rounds rounds(e, WORDS, scores,
        [&](Encoder & en, const Trip & p) {
            use(en);
            for (int step = 0; step < 2; ++step) {
                for (int i = 0; i < chats; ++i) {
                    const Span table = tables + size_t(i)*BLOCKS*8;
                    en.chat(i);
                    if (step) en.step("made.store", "made_store", {p.lines, table}, MTLSizeMake(size_t(each), LAYERS*PARTS, 1), one);
                    else en.step("made.scores", "made_scores", {p.lines, table, scores}, MTLSizeMake(WORDS, size_t(each), 1), one, WORDS);
                }
                if (!step) en.wait();
            }
        },
        [&](Encoder & en, const Trip & p) {
            for (int i = 0; i < chats; ++i) {
                const size_t n = size_t(i);
                en.chat(i);
                en.step("round.settle", "round_settle", {p.records + n*Rounds::RECORD, tables + n*BLOCKS*8}, MTLSizeMake(PARTS, LAYERS, 1), one, Settle{BLOCK, BYTES});
            }
            en.wait();
            for (int i = 0; i < chats; ++i) {
                const size_t n = size_t(i);
                const uint a[2] = {WORDS, uint(each)};
                en.step("made.guess", "made_guess", {p.next_checks + (n + 1)*sizeof(Check), p.next_lines, tables + n*BLOCKS*8}, one, one, a, sizeof a);
            }
        });
    int bad = 0, answers = 0, tokens = 0, sent = 0, late = 0;
    for (int turn = 0; turn < 120; ++turn) {
        g.seed(uint(turn) + 1000);                              // the same texts on every chip, whatever happened before
        chats = turn%3 ? 1 : 1 + int(below(4)); each = chats == 1 ? 1 + int(below(16)) : 1 + int(below(uint(ROWS/chats)));
        std::vector<Rounds::Start> starts;
        std::vector<std::vector<uint>> texts;
        std::vector<std::vector<uint>> want, got(static_cast<size_t>(chats));
        std::vector<uint> done(static_cast<size_t>(chats)), ended(static_cast<size_t>(chats));
        const int stop = turn%5 == 4 ? int(below(6)) : -1;      // chat 0 is stopped from outside after so many rounds
        for (int i = 0; i < chats; ++i) {
            std::vector<uint> text(1 + below(turn%2 ? 600 : 5));
            for (auto & t : text) t = below(WORDS);
            for (size_t j = 0; j + 1 < text.size(); ++j) {
                auto * at = (uint8_t *) ((id<MTLBuffer>) blocks[size_t(i)*BLOCKS + j/BLOCK]).contents;
                for (size_t s = 0; s < LAYERS*PARTS; ++s) std::fill_n((uint *) (at + (s*BLOCK + j%BLOCK)*BYTES), BYTES/4, text[j]);
            }
            const bool greedy = below(2);
            Rounds::Start s{wish(WORDS, greedy ? 0 : 0.8, greedy ? 0 : 40, greedy ? 1 : 0.95, 0, g(), {1, 2, 3, 4, 5, 6, 7, 8}), 1 + int(below(300)), text.back(), uint(text.size() - 1)};
            texts.push_back(text);
            want.push_back(answer(text, s.wish, s.left, done[size_t(i)]));
            starts.push_back(s);
        }
        rounds.begin(starts, each);
        int number = 0;
        for (;;) {
            // mostly two rounds under way, sometimes one, sometimes none for a moment
            while ((turn%4 || !rounds.under_way() || below(2)) && rounds.send()) {}
            const Record * r = rounds.next();
            if (!r) break;
            ++sent;
            for (int i = 0; i < chats; ++i) {
                const size_t n = size_t(i);
                if (ended[n] && r[i].kept) ++late;
                got[n].insert(got[n].end(), r[i].tokens, r[i].tokens + r[i].kept);
                if (r[i].done && !ended[n]) ended[n] = r[i].done;
            }
            if (number++ == stop) rounds.halt(0);
        }
        for (int i = 0; i < chats; ++i) {
            const size_t n = size_t(i);
            ++answers; tokens += int(got[n].size());
            bool good = got[n] == want[n] && ended[n] == done[n];
            if (!good && !i && stop >= 0 && ended[n] == ROUND_HALT) good = got[n].size() < want[n].size() && std::equal(got[n].begin(), got[n].end(), want[n].begin());
            if (good) continue;
            size_t same = 0;
            while (same < got[n].size() && same < want[n].size() && got[n][same] == want[n][same]) ++same;
            printf("DIFFERENT: turn %d, chat %d of %d, %d rows each: %zu of %zu tokens, the first %zu the same, end %u instead of %u\n", turn, i, chats, each, got[n].size(), want[n].size(), same, ended[n], done[n]);
            if (same < got[n].size() && same < want[n].size()) {
                // would the chip's token be right behind another text? How far is it from winning?
                auto text = texts[n];
                text.insert(text.end(), want[n].begin(), want[n].begin() + int(same));
                const auto & w = starts[n].wish;
                const auto x = scores_of(text);
                const auto all = allowed(x.data(), w);
                printf("    temperature %s, position %zu, %zu tokens allowed.", w.cold ? "0.8" : "0", text.size(), all.size());
                for (const uint t : {got[n][same], want[n][same]}) {
                    const int score = round_fixed(x[t]), best = round_fixed(x[all[0].token]);
                    size_t place = 0;
                    while (place < all.size() && all[place].token != t) ++place;
                    printf(" %s %u: number %zu of the allowed, gap %.4f, luck %.6f.", t == got[n][same] ? "Chip" : "Processor", t, place + 1, round_gap(best, score)/1048576.0, round_luck(round_behind(round_gap(best, score), w.cold), t, uint(text.size()), w.seed[0], w.seed[1])/16777216.0);
                }
                puts("");
                // the same choice alone, with the same scores: as the first row, at this place and at the next ones
                Chooser alone(e, WORDS);
                Span room{e.room(1 << 16), 0}, one_row{e.room(WORDS*4), 0};
                memcpy(one_row.buffer.contents, x.data(), WORDS*4);
                auto at = [&](int i) { return room + size_t(i)*4096; };
                uint edge = 0;
                for (const auto & a : all) edge = std::max(edge, a.gap);
                printf("    alone on the chip:");
                for (uint more = 0; more < 4; ++more) {
                    const uint place = uint(text.size()) + more;
                    auto * to = (char *) room.buffer.contents;
                    *(Wish *) to = w; *(Chain *) (to + 4096) = Chain{0, 5, 0, 0, 0, {}};
                    for (int i = 0; i < 2; ++i) ((Check *) (to + 2*4096))[i] = Check{1, place - 1, place - 1, 0, 0, 1, 0, 0};
                    *(Line *) (to + 3*4096) = Line{text.back(), 0, 0, 1};
                    alone.clean();
                    id<MTLCommandBuffer> cb = [e.queue commandBuffer];
                    Encoder en;
                    en.engine = &e;
                    en.enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
                    en.checks = at(2); en.counts[0] = en.counts[1] = 1;
                    en.chat(0);
                    alone.encode(en, w, 1, one_row, at(3), at(0), at(1), at(4), at(5), at(6));
                    [en.enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
                    const auto & cut = *(const Cut *) ((const char *) alone.cuts.buffer.contents + alone.cuts.at);
                    printf(" place %u: %u (processor %d), last gap %u (processor %u), sum wanted %llu;", place, ((const Record *) (to + 4*4096))->tokens[0], choose(x.data(), w, place), cut.limit, edge, (unsigned long long) cut.whole);
                }
                ulong sum = 0, before = 0;
                for (const auto & a : all) { const uint s = round_share(round_behind(a.gap, 65536)); sum += s; if (a.gap < edge) before += s; }
                printf(" processor's sum up to its edge %llu, without the edge %llu\n", (unsigned long long) sum, (unsigned long long) before);
            }
            ++bad;
        }
    }
    printf("%d answers, %d tokens in %d rounds: %d answers different, %d rounds with tokens after the end\n", answers, tokens, sent, bad, late);
    return bad + late;
}

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    need(argc == 4, "rounds compile|check CORE MADE_UP");
    Engine e({argv[2], argv[3]});
    int bad = 0;
    if (std::string(argv[1]) == "compile") for (const char * f : {"made_store", "made_scores", "made_guess", "round_settle"}) { if (e.where.count(f)) e.pipeline(f, 1); else { printf("%s is missing\n", f); ++bad; } }
    else bad = check(e);
    puts(bad ? "NOT good" : "good");
    return bad != 0;
}
