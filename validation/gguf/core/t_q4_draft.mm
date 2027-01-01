// t_q4_draft CORE_FOLDER TARGET.gguf DRAFT.gguf REFERENCE [STRIDE]: Qwen4's draft on the engine against recorded texts. TARGET only gives the embedding and the output table, so a file
// with the first layers is enough. REFERENCE (q4_draft_reference.py): texts that Qwen4 wrote, what its layers handed to the draft, and the guesses of a copy of the draft in numpy
// with the weights before they were made 8 bits. Every pass from there: the same 16 words, the same chain? How many rounds would a text take with either?
// Then whole rounds with one and two chats against the same passes one by one, and times. Without files it only compiles all kernels.
#include "../../../metalport/gguf/core/qwen4_draft/draft.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>

using namespace core;
namespace D = qwen4_draft;

struct Few : Model {
    qwen4::Layer start, end; const Choice * table;
    Few(Engine & e, const std::string & path, int room) : Model(e, path, room, false) { fill({}, start, "token_embd"); fill({}, end, "output.weight"); load(start); table = choose("qwen4.table", end); load(end); }
    std::unique_ptr<Chat> chat(bool) override { return nullptr; }
    int vocabulary() const override { return 0; }
    void encode(Pass &, const std::vector<Part> &, const Places &) override {}
    Span score_place() const override { return {}; }
};
// name [16], tokens, prompt, rows of values, passes; then tokens, values [rows][5][2048], and of each pass the 16 words of 7 places (any order), its chain and the chain's chances
struct Text { std::string name; int tokens, prompt, rows, passes; const int32_t * ids; const float * values; const int32_t * top, * chain; const float * chance; };
static NSData * file;
static std::vector<Text> texts_of(const char * path) {
    file = [NSData dataWithContentsOfFile:@(path) options:NSDataReadingMappedAlways error:nil];
    if (!file) fail("no %s", path);
    std::vector<Text> out;
    for (const char * p = (const char *) file.bytes, * end = p + file.length; p < end;) {
        Text t; int32_t h[4]; memcpy(h, p + 16, 16); t.name = p; p += 32;
        t.tokens = h[0]; t.prompt = h[1]; t.rows = h[2]; t.passes = h[3];
        t.ids = (const int32_t *) p; p += size_t(h[0])*4;
        t.values = (const float *) p; p += size_t(h[2])*D::TAKEN*D::WIDTH*4;
        t.top = (const int32_t *) p; p += size_t(h[3])*7*16*4;
        t.chain = (const int32_t *) p; p += size_t(h[3])*7*4;
        t.chance = (const float *) p; p += size_t(h[3])*7*4;
        need(p <= end, "the reference is cut off");
        out.push_back(t);
    }
    return out;
}
template<class T> static const T * in(Span s) { return (const T *) ((const char *) s.buffer.contents + s.at); }
static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v.empty() ? 0 : v[v.size()/2]; }

struct Bench {
    Engine & engine; D::Draft & draft; id<MTLBuffer> memory; id<MTLCommandBuffer> cb = nil; Encoder e; double ms = 0;
    Bench(Engine & en, D::Draft & d) : engine(en), draft(d), memory(en.room(16384)) { e.engine = &engine; }
    Span span(size_t at) const { return {memory, at}; }
    template<class T> T * in(size_t at) { return (T *) ((char *) memory.contents + at); }
    template<class F> double run(F f) {
        if (engine.trace) { f(); return 0; }
        cb = [engine.queue commandBuffer]; e.enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]; [e.enc useResources:e.held.data() count:e.held.size() usage:MTLResourceUsageRead | MTLResourceUsageWrite]; e.open = e.bound = false;
        f();
        [e.enc endEncoding]; [cb commit]; [cb waitUntilCompleted]; if (cb.error) fail("%s", cb.error.localizedDescription.UTF8String);
        return (cb.GPUEndTime - cb.GPUStartTime)*1e3;
    }
    void inputs(const Text & t, int row, int token) { for (int k = 0; k < D::TAKEN; ++k) memcpy((char *) draft.taken[k].buffer.contents + draft.taken[k].at + size_t(row)*D::WIDTH*4, t.values + (size_t(token)*D::TAKEN + size_t(k))*D::WIDTH, D::WIDTH*4); }
    double store(const Text & t, int from, int rows, D::Memory & m) {
        for (int i = 0; i < rows; ++i) { inputs(t, i, from + i); in<Line>(1024)[i] = {0, uint32_t(i), uint32_t(std::max(0, i - 1)), (2u << i) - 1}; }
        in<Check>(0)[0] = in<Check>(0)[1] = {uint32_t(rows), uint32_t(from), uint32_t(from), 0, 0, 0, 0, 0};
        e.checks = span(0); e.counts[0] = e.counts[1] = rows;
        core::Places check; check.guests[0].rows = rows; check.lines = span(1024);
        return run([&] { draft.store(e, check, {&m}); });
    }
    double pass(int at, int token, D::Memory & m, int times = 1) {
        in<Check>(2048)[0] = in<Check>(2048)[1] = {8, uint32_t(at), uint32_t(at), 0, 0, 1, 0, 0};
        in<Line>(3072)[0] = {uint32_t(token), 0, 0, 1};
        e.checks = span(2048); e.counts[0] = e.counts[1] = D::PLACES;
        D::Places p = draft.places; p.table[0] = m.table; p.next = span(3072);
        return run([&] { e.chat(0); for (int i = 0; i < times; ++i) draft.pass(e, D::PLACES, p); })/times;
    }
};

int main(int argc, char ** argv) { @autoreleasepool {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    if (argc < 2) fail("usage: CORE_FOLDER TARGET DRAFT REFERENCE [STRIDE]");
    Engine engine({argv[1]});
    printf("%s\n", engine.chip.device.name.UTF8String);
    if (argc < 5) {
        for (auto & w : ways()) if (!strncmp(w.part, "qdraft.", 7)) { if (!engine.has(w)) { const size_t n = strlen(w.name); if (engine.chip.unit || n < 5 || strcmp(w.name + n - 5, ".unit")) fail("%s lacks a kernel", w.name); continue; } for (auto & f : w.functions) engine.pipeline(f, 8); printf("%s\n", w.name); }
        for (const char * f : {"qdraft_learn", "qdraft_chain"}) engine.pipeline(f, 8);
        return 0;
    }
    const int stride = argc > 5 ? atoi(argv[5]) : 1;
    const auto texts = texts_of(argv[4]);
    int room = 0;
    for (const auto & t : texts) room = std::max(room, (t.tokens + 511)/256*256);
    Few target(engine, argv[2], room);
    D::Draft draft(engine, argv[3], room, {target.start, target.end, target.table});
    if (getenv("FEW")) draft.places.words = D::Draft::FIRST;
    target.list(); draft.list();
    printf("weights and places of the draft %.2f GB, %zu texts\n", double(draft.resident)/1e9, texts.size());
    Bench b(engine, draft);
    int bad = 0, places = 0, same = 0, passes = 0, equal = 0, all_rounds[2] = {0, 0};
    double off = 0;
    std::vector<double> times;
    for (const auto & t : texts) @autoreleasepool {
        D::Memory memory(engine, room, true);
        b.e.held = {memory.held[0]};
        int fed = 0, n_equal = 0, n = 0, n_same = 0;
        std::vector<int> right[2];          // guesses that hold, by pass: ours, the reference's
        for (int i = 0; i < t.passes; i += stride) @autoreleasepool {
            const int at = t.prompt + i;
            while (fed < at) { const int k = std::min(ROWS, at - fed); b.store(t, fed, k, memory); fed += k; }
            times.push_back(b.pass(at, t.ids[at], memory));
            const int32_t * ids = in<int32_t>(draft.places.ids), * top = t.top + size_t(i)*7*16, * chain = t.chain + size_t(i)*7;
            const float * pairs = in<float>(draft.places.pairs), * unary = in<float>(draft.places.unary);
            for (int d = 1; d <= 7; ++d) { ++places; int found = 0; for (int c = 0; c < 16; ++c) found += std::count(top + (d - 1)*16, top + d*16, ids[d*16 + c]) == 1; n_same += found == 16; if (!std::isfinite(unary[d*16])) ++bad; }
            D::Learnt l; D::chain_forget(l);
            D::ChainRule rule = draft.rule; rule.rows = 8; rule.fixed = 1;
            Line lines[8]; lines[0].token = uint32_t(t.ids[at]);
            D::chain_lines(ids, pairs, l, rule, lines);
            bool still = true; int hold[2] = {0, 0}; bool on[2] = {true, true};
            for (int d = 0, pick = 0; d < 7; ++d) {
                if (still) {        // the chance of the same guess behind the same ones
                    const float * s = pairs + ((d + 1)*16 + pick)*16; float best = s[0], sum = 0; int who = 0;
                    for (int c = 1; c < 16; ++c) if (s[c] > best) { best = s[c]; who = c; }
                    for (int c = 0; c < 16; ++c) sum += std::exp(s[c] - best);
                    pick = who;
                    if (int(lines[d + 1].token) != chain[d]) still = false; else off = std::max(off, double(std::abs(1/sum - t.chance[size_t(i)*7 + size_t(d)])));
                }
                const int want = at + 1 + d < t.tokens ? t.ids[at + 1 + d] : -1;
                on[0] = on[0] && int(lines[d + 1].token) == want; on[1] = on[1] && chain[d] == want; hold[0] += on[0]; hold[1] += on[1];
            }
            n_equal += still; ++n;
            right[0].push_back(hold[0]); right[1].push_back(hold[1]);
        }
        int rounds[2] = {0, 0};
        if (stride == 1) for (int v = 0; v < 2; ++v) for (int at = 0; at < t.passes; at += 1 + right[v][size_t(at)]) ++rounds[v];
        passes += n; equal += n_equal; same += n_same; all_rounds[0] += rounds[0]; all_rounds[1] += rounds[1];
        printf("%-8s same 16 words in %d of %d places, same chain in %d of %d passes, rounds with 7 guesses %d (reference %d)\n", t.name.c_str(), n_same, n*7, n_equal, n, rounds[0], rounds[1]);
    }
    printf("all: same 16 words %.2f%%, same chain %.2f%%, largest difference of a chance %.3f, rounds %d (reference %d), pass %.2f ms\n", 100.0*same/places, 100.0*equal/passes, off, all_rounds[0], all_rounds[1], median(times));
    {   // a pass with all words and with the first part, in turns, behind the last text
        const auto & t = texts.back();
        D::Memory m(engine, room, true); b.e.held = {m.held[0]};
        const int at = t.prompt + t.passes - 1;
        for (int fed = 0; fed < at;) { const int k = std::min(ROWS, at - fed); b.store(t, fed, k, m); fed += k; }
        const int was = draft.places.words; std::vector<double> ms[2];
        for (int i = 0; i < 24; ++i) { draft.places.words = i%2 ? D::Draft::FIRST : D::TOKENS; const double x = b.pass(at, t.ids[at], m, 4); if (i > 3) ms[i%2].push_back(x); }
        draft.places.words = was;
        printf("four passes in one submission, each: all words %.2f ms, the first %d %.2f ms\n", median(ms[0]), D::Draft::FIRST, median(ms[1]));
    }
    bad += equal < 0.9*passes || std::abs(all_rounds[0] - all_rounds[1]) > 0.02*all_rounds[1];

    // whole rounds: some of each chat's rows stay, in 1 chat of 8 rows or 2 of 4. The same guesses as storing the text and one pass alone
    std::mt19937 random(3);
    const auto & t = texts.back(); const auto & u = texts.front();
    const Text * who[2] = {&t, &u};
    D::Memory memory(engine, room, true), other(engine, room, true);
    D::Memory * both[2] = {&memory, &other};
    b.e.held = {memory.held[0], other.held[0]};
    std::vector<double> rounds; int wrong = 0, compared = 0;
    for (int n = 0; n < 12; ++n) for (int chats : {1, 2}) @autoreleasepool {
        const int each = 8/chats;
        constexpr size_t CHECKS = 4096, LINES = 5120, RECORDS = 6144, NEXT = 9216, NEXT_LINES = 10240;
        std::vector<Line> expected; std::vector<uint32_t> expected_rows;
        for (int c = 0; c < chats; ++c) {
            const Text & x = *who[c];
            const int from = 40 + int(random()%unsigned(std::min(x.rows, x.tokens) - 60)), kept = 1 + int(random()%unsigned(each)), token = x.ids[from + kept];
            for (int f = 0; f < from + kept; f += ROWS) b.store(x, f, std::min(ROWS, from + kept - f), *both[c]);
            b.pass(from + kept, token, *both[c]);
            std::vector<Line> lines(size_t(each), Line{}); lines[0] = {uint32_t(token), 0, 0, 1};
            D::Learnt l; D::chain_forget(l); D::ChainRule rule = draft.rule; rule.rows = uint32_t(each);
            expected_rows.push_back(D::chain_lines(in<int>(draft.places.ids), in<float>(draft.places.pairs), l, rule, lines.data()));
            expected.insert(expected.end(), lines.begin(), lines.end());
            for (int at = from; at < from + kept; ++at) for (int part = 0; part < D::LAYERS*2*D::SHARED; ++part) memset((char *) ((id<MTLBuffer>) both[c]->held[0]).contents + size_t(at/BLOCK)*D::LAYERS*D::SHARE + size_t(part*BLOCK + at%BLOCK)*D::HEAD*2, 0x7e, D::HEAD*2);
            b.in<Check>(CHECKS)[c + 1] = {uint32_t(each), uint32_t(from), uint32_t(from), 0, 0, 1, uint32_t(c*each), 0};
            b.in<Check>(NEXT)[c + 1] = {1, uint32_t(from + kept), uint32_t(from + kept), uint32_t(kept), 1, 1, uint32_t(c*each), 0};
            b.in<Record>(RECORDS + size_t(c)*Rounds::RECORD)->kept = uint32_t(kept);
            for (int r = 0; r < each; ++r) b.in<Line>(LINES)[c*each + r] = {0, uint32_t(r), uint32_t(std::max(0, r - 1)), (2u << r) - 1};
            b.in<Line>(NEXT_LINES)[c*each] = {uint32_t(token), 0, 0, 1};
            both[c]->copy() = {}; D::chain_forget(both[c]->learnt());
            b.in<int>(12288)[c] = from;
        }
        for (int c = 0; c < chats; ++c) for (int r = 0; r < each; ++r) b.inputs(*who[c], c*each + r, b.in<int>(12288)[c] + r);
        b.in<Check>(CHECKS)[0] = b.in<Check>(NEXT)[0] = {uint32_t(chats*each), 0, 0, 0, 0, 1, 0, 0};
        b.e.checks = b.span(CHECKS); b.e.counts[0] = chats*each; b.e.counts[1] = b.e.counts[2] = each;
        const double ms = b.run([&] { draft.guess(b.e, {b.span(CHECKS), b.span(LINES), b.span(RECORDS), b.span(NEXT), b.span(NEXT_LINES)}, each, std::vector<D::Memory *>(both, both + chats)); });
        if (chats == 1) rounds.push_back(ms);
        for (int c = 0; c < chats; ++c) { ++compared; const bool good = !memcmp(b.in<Line>(NEXT_LINES) + c*each, expected.data() + c*each, sizeof(Line)*size_t(each)) && b.in<Check>(NEXT)[c + 1].rows == expected_rows[size_t(c)]; if (!good && !wrong++) printf("round %d, chat %d of %d: other guesses than one by one\n", n, c, chats); }
    }
    printf("whole rounds with one and two chats: %d of %d chains as one by one. One chat's round %.2f ms\n", compared - wrong, compared, median(rounds));
    bad += wrong;
    std::vector<double> warm;
    for (int i = 0; i < 10; ++i) warm.push_back(b.pass(200, t.ids[200], memory, 4));
    printf("pass, four in one submission, 200 stored: %.2f ms\n", median(warm));
    if (engine.trace) { engine.times.clear(); for (int i = 0; i < 5; ++i) b.pass(200, t.ids[200], memory); printf("five passes:\n"); engine.report(5); }
    printf("%s\n", bad ? "FAILED" : "finished");
    return bad > 0;
} }
