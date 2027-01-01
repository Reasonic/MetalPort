// t_muse_draft CORE_FOLDER TARGET.gguf DRAFT.gguf REFERENCE [REPEATS]: Muse's draft on the engine, against llama.cpp's values (t_core_draft_ref.cpp).
// Every recorded pass is calculated from the recorded inputs, with 8 and with 16 places: the same 16 candidates? The same guesses of a chain? For three
// passes also the values of every step. Then Draft::guess with two chats at once against the same passes one by one, and the times. CORE_TRACE=1: of every step
// (slow, so with DRAFT_PASSES=4).
// Without files it only compiles all kernels. Ways are chosen as in the engine (CORE_NO, CORE_ONLY).
#include "../../../metalport/gguf/core/muse_draft/draft.h"
#include "../../../metalport/gguf/core/muse_draft/grow.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <set>

using namespace core;
namespace D = muse_draft;

// The two weights of the target that the draft uses, and its output table
struct Few : Model {
    muse::Layer start, end; const Choice * table;
    Few(Engine & e, const std::string & path, int room) : Model(e, path, room, false) { fill({}, start, "token_embd"); fill({}, end, "output.weight"); load(start); table = choose("muse.table", end); load(end); }
    std::unique_ptr<Chat> chat(bool) override { return nullptr; }
    int vocabulary() const override { return 0; }
    void encode(Pass &, const std::vector<Part> &, const Places &) override {}
    Span score_place() const override { return {}; }
};

struct Recorded { int rows, columns; const float * x; };
static std::map<std::string, Recorded> records; static std::vector<int> passes; static NSData * records_file;
static std::string name_of(const std::string & n, int at, int rows) { return n + "@" + std::to_string(at) + "/" + std::to_string(rows); }
static void load_records(const char * path) {       // name (32 bytes), position, rows, columns, FP32
    records_file = [NSData dataWithContentsOfFile:@(path) options:NSDataReadingMappedAlways error:nil];
    if (!records_file) fail("no %s", path);
    const char * p = (const char *) records_file.bytes, * end = p + records_file.length;
    std::set<int> at;
    while (p + 44 <= end) {
        int32_t h[3]; memcpy(h, p + 32, 12);
        const std::string name(p);
        const auto * x = (const float *) (p + 44);
        p += 44 + size_t(h[1])*size_t(h[2])*4;
        if (p > end) fail("%s is cut off", path);
        records[name_of(name, h[0], h[1])] = {h[1], h[2], x};
        if (name == "pairs") at.insert(h[0]);
    }
    passes.assign(at.begin(), at.end());
}
static const Recorded & first_of(const std::string & name) { for (auto & [n, r] : records) if (!n.rfind(name + "@", 0)) return r; fail("no %s", name.c_str()); }

struct Bench {
    Engine & engine; D::Draft & draft; id<MTLBuffer> memory; id<MTLCommandBuffer> cb = nil; Encoder e; double ms = 0;
    Bench(Engine & en, D::Draft & d) : engine(en), draft(d), memory(en.room(16384)) { e.engine = &engine; }
    Span span(size_t at) const { return {memory, at}; }
    template<class T> T * in(size_t at) { return (T *) ((char *) memory.contents + at); }
    void begin() { if (engine.trace) return; cb = [engine.queue commandBuffer]; e.enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]; [e.enc useResources:e.held.data() count:e.held.size() usage:MTLResourceUsageRead | MTLResourceUsageWrite]; e.open = e.bound = false; }
    void finish() { if (engine.trace) return; [e.enc endEncoding]; [cb commit]; [cb waitUntilCompleted]; if (cb.error) fail("%s", cb.error.localizedDescription.UTF8String); ms += (cb.GPUEndTime - cb.GPUStartTime)*1e3; }
    template<class F> double run(F f) { ms = 0; begin(); f(); finish(); return ms; }
    void inputs(const Recorded & r, int row, int token) { for (int k = 0; k < D::TAKEN; ++k) memcpy((char *) draft.taken[k].buffer.contents + draft.taken[k].at + size_t(row)*D::WIDTH*4, r.x + (size_t(token)*D::TAKEN + size_t(k))*D::WIDTH, D::WIDTH*4); }
    // text [from, from + rows) to the chat's memory
    double store(const Recorded & r, int from, int rows, D::Memory & m) {
        for (int i = 0; i < rows; ++i) { inputs(r, i, from + i); in<Line>(1024)[i] = {0, uint32_t(i), uint32_t(std::max(0, i - 1)), (2u << i) - 1}; }
        in<Check>(0)[0] = in<Check>(0)[1] = {uint32_t(rows), uint32_t(from), uint32_t(from), 0, 0, 0, 0, 0};
        e.checks = span(0); e.counts[0] = e.counts[1] = rows;
        core::Places check; check.guests[0].rows = rows; check.lines = span(1024);
        return run([&] { draft.store(e, check, {&m}); });
    }
    void prepare(int at, int token, int count, D::Memory & m, D::Places & p) {
        in<Check>(2048)[0] = in<Check>(2048)[1] = {uint32_t(count), uint32_t(at), uint32_t(at), 0, 0, 1, 0, 0};
        in<Line>(3072)[0] = {uint32_t(token), 0, 0, 1};
        e.checks = span(2048); e.counts[0] = e.counts[1] = count;
        p = draft.places; p.table[0] = m.table; p.next = span(3072);
    }
    double pass(int at, int token, int count, D::Memory & m) { D::Places p; prepare(at, token, count, m, p); return run([&] { e.chat(0); draft.pass(e, count, p); }); }
};
template<class T> static const T * in(Span s) { return (const T *) ((const char *) s.buffer.contents + s.at); }
static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v.empty() ? 0 : v[v.size()/2]; }

int main(int argc, char ** argv) { @autoreleasepool {
    if (argc < 2) fail("usage: CORE_FOLDER TARGET DRAFT REFERENCE [REPEATS]");
    Engine engine({argv[1]});
    printf("%s\n", engine.chip.device.name.UTF8String);
    if (argc < 5) {
        for (auto & w : ways()) if (!strncmp(w.part, "draft.", 6)) { if (!engine.has(w)) { const size_t n = strlen(w.name); if (engine.chip.unit || n < 5 || strcmp(w.name + n - 5, ".unit")) fail("%s lacks a kernel", w.name); continue; } for (int rows : {8, 16}) for (auto & f : w.functions) engine.pipeline(f, rows); printf("%s\n", w.name); }
        return 0;
    }
    const int repeats = argc > 5 ? atoi(argv[5]) : 9;
    load_records(argv[4]);
    if (const char * n = getenv("DRAFT_PASSES")) passes.erase(passes.begin() + atoi(n), passes.end() - 1);       // only the first ones, and the last
    const Recorded inputs = first_of("inputs"), tokens = first_of("tokens");
    const int room = (inputs.rows + 511)/256*256;
    Few target(engine, argv[2], room);
    D::Draft draft(engine, argv[3], room, {target.start, target.end, target.table});
    draft.list();
    printf("weights and places %.2f GB, %zu recorded passes\n", double(draft.resident)/1e9, passes.size());
    D::Memory memory(engine, room, true), other(engine, room, true);
    Bench b(engine, draft);
    b.e.held = {memory.held[0], other.held[0]};
    int bad = 0;

    struct Score { int places = 0, same = 0, chains = 0, equal = 0, guesses = 0, right = 0; double off = 0; };
    std::map<int, Score> score; std::vector<double> stores;
    const std::set<int> details = {passes.front(), passes[passes.size()/3], passes.back()};
    int fed = 0;
    for (int at : passes) @autoreleasepool {
        while (fed < at) { const int n = std::min(ROWS, at - fed); const double ms = b.store(inputs, fed, n, memory); if (n == ROWS) stores.push_back(ms); fed += n; }
        if (at == passes.front()) for (int l = 0; l < D::LAYERS; ++l) for (bool value : {false, true}) {
            const auto r = records.find(name_of((value ? "Vcur_injected-" : "Kcur_injected-") + std::to_string(l), at, at));
            if (r == records.end()) { printf("no reference for the stored ones of layer %d\n", l); continue; }
            double d = 0, s = 0;
            for (int t = 0; t < at; ++t) for (int h = 0; h < D::SHARED; ++h) for (int i = 0; i < D::HEAD; ++i) {
                const double want = r->second.x[(t*D::SHARED + h)*D::HEAD + i], got = ((const __fp16 *) ((id<MTLBuffer>) memory.held[0]).contents)[size_t(t/muse::BLOCK)*D::LAYERS*D::SHARE/2 + size_t((l*2*D::SHARED + (value ? D::SHARED : 0) + h)*muse::BLOCK + t%muse::BLOCK)*D::HEAD + size_t(i)];
                d += (want - got)*(want - got); s += want*want;
            }
            printf("stored %s of layer %d: error %.1e\n", value ? "values" : "keys  ", l, std::sqrt(d/s));
        }
        for (int count : {8, 16}) {
            const auto want = records.find(name_of("pairs", at, count));
            if (want == records.end()) fail("no pairs at %d with %d places", at, count);
            if (details.count(at) && !engine.trace) {
                printf("%d stored, %d places:", at, count);
                draft.seen = [&](const char * n, int layer, Span s) {
                    b.finish();
                    const std::string name = layer < 0 ? n : std::string(n) + "-" + std::to_string(layer);
                    const auto r = records.find(name_of(name, at, count));
                    double worst = 0;
                    if (r != records.end()) for (int i = 0; i < count; ++i) { double d = 0, q = 0; for (int c = 0; c < D::WIDTH; ++c) { const double w = r->second.x[size_t(i)*D::WIDTH + size_t(c)], g = in<float>(s)[size_t(i)*D::WIDTH + size_t(c)]; d += (w - g)*(w - g); q += w*w; } worst = std::max(worst, std::isfinite(d) ? std::sqrt(d/q) : INFINITY); }
                    if (r == records.end()) printf(" %s ?", name.c_str()); else printf(" %s %.1e", name.c_str(), worst);
                    b.begin(); b.e.chat(0);
                };
            }
            b.pass(at, int(tokens.x[at]), count, memory);
            if (draft.seen) { draft.seen = nullptr; printf("\n"); }
            auto & s = score[count];
            const int * ids = in<int>(draft.places.ids); const float * pairs = in<float>(draft.places.pairs);
            int x = 0, y = 0; bool chain = true;
            for (int i = 1; i < count; ++i) {
                const float * r = want->second.x + i*272;
                int hits = 0;
                for (int c = 0; c < D::BEST; ++c) hits += std::count(ids + i*D::BEST, ids + (i + 1)*D::BEST, int(r[c])) > 0;
                ++s.places; s.same += hits == D::BEST;
                const float * u = r + 16 + x*16, * v = pairs + (i*16 + y)*16;
                x = int(std::max_element(u, u + 16) - u); y = int(std::max_element(v, v + 16) - v);
                if (chain) {
                    const double off = std::abs(u[x] - v[y]);
                    s.off = std::max(s.off, off);
                    if (off > 0.1 || int(r[x]) != ids[i*16 + y]) {          // why: is it a word at the edge of the 16?
                        const float * raw = in<float>(draft.places.scores) + size_t(i)*D::TOKENS, * unary = in<float>(draft.places.unary) + i*16;
                        const int a = int(r[x]), b_ = ids[i*16 + y], last16 = ids[i*16 + 15];
                        const auto here = [&](int t) { return std::count(ids + i*16, ids + (i + 1)*16, t) ? "in" : "not in"; }; const auto there = [&](int t) { return std::count(r, r + 16, float(t)) ? "in" : "not in"; };
                        printf("  %d stored, place %d of %d: stock guesses %d with %.3f, we %d with %.3f. Stock's is %s our 16, its own score here %.4f, our 16th (%d) has %.4f and is %s stock's 16. Ours is %s stock's 16, own score %.4f\n",
                            at, i, count, a, u[x], b_, v[y], here(a), raw[a], last16, unary[15], there(last16), there(b_), raw[b_]);
                        for (int c = 0; c < 16; ++c) if (!std::count(ids + i*16, ids + (i + 1)*16, int(r[c]))) printf("    stock's %d is missing here: own score %.4f, %.4f behind our 16th\n", int(r[c]), raw[int(r[c])], unary[15] - raw[int(r[c])]);
                    }
                }
                if (chain) { chain = int(r[x]) == ids[i*16 + y]; ++s.guesses; s.right += chain; }
            }
            ++s.chains; s.equal += chain;
        }
    }
    for (auto & [count, s] : score) {
        printf("%2d places: same 16 candidates in %d of %d places, same chain in %d of %d passes, %d of %d guesses up to the first other one, largest difference of their scores %.3f\n", count, s.same, s.places, s.equal, s.chains, s.right, s.guesses, s.off);
        // Candidates at the edge change with every rounding, so they only warn. What a way costs is tokens a round: t_muse_guesses and compare_guesses.py
        if (s.same < 0.99*s.places) printf("           warning: fewer than 99%% of the places have the same candidates\n");
        bad += s.equal < 0.98*s.chains;
    }

    // A whole round of two chats. Each has 8 rows of which some stay, scattered as in a tree. It must leave the same guesses as storing them as text and one pass alone.
    std::mt19937 random(3);
    const int last = passes.back();
    std::vector<double> rounds;
    int trees = 0, wrong = 0;
    for (int n = 0; n < 12; ++n) for (int chats : {1, 2}) @autoreleasepool {
        const int each = 16/chats, count = each;
        D::Memory * both[2] = {&memory, &other};
        const int from[2] = {256 + int(random()%unsigned(last - 320)), 40 + int(random()%200)};
        std::vector<Line> expected;
        uint32_t path[2][16]; int kept[2];
        for (int c = 0; c < chats; ++c) {
            kept[c] = 1 + int(random()%unsigned(each));
            std::vector<uint32_t> all; for (int i = 1; i < each; ++i) all.push_back(uint32_t(i));
            std::shuffle(all.begin(), all.end(), random); all.resize(size_t(kept[c] - 1)); all.push_back(0); std::sort(all.begin(), all.end());
            std::copy(all.begin(), all.end(), path[c]);
            for (int f = 0; f < from[c] + kept[c]; f += ROWS) b.store(inputs, f, std::min(ROWS, from[c] + kept[c] - f), *both[c]);
            b.pass(from[c] + kept[c], int(tokens.x[from[c] + kept[c]]), count, *both[c]);
            std::vector<Line> lines(size_t(each), Line{});
            D::grow_tree(in<int>(draft.places.ids), in<float>(draft.places.pairs), int(tokens.x[from[c] + kept[c]]), {uint32_t(each), uint32_t(count), engine.chip.unit}, lines.data());
            expected.insert(expected.end(), lines.begin(), lines.end());
        }
        // wipe what the round has to write again
        for (int c = 0; c < chats; ++c) for (int t = from[c]; t < from[c] + kept[c]; ++t) for (int part = 0; part < D::LAYERS*2*D::SHARED; ++part) memset((char *) ((id<MTLBuffer>) both[c]->held[0]).contents + size_t(t/muse::BLOCK)*D::LAYERS*D::SHARE + size_t(part*muse::BLOCK + t%muse::BLOCK)*D::HEAD*2, 0x7e, D::HEAD*2);
        constexpr size_t CHECKS = 4096, LINES = 5120, RECORDS = 6144, NEXT = 9216, NEXT_LINES = 10240;
        for (int c = 0; c < chats; ++c) {
            b.in<Check>(CHECKS)[c + 1] = {uint32_t(each), uint32_t(from[c]), uint32_t(from[c]), 0, 0, 1, uint32_t(c*each), 0};
            b.in<Check>(NEXT)[c + 1] = {1, uint32_t(from[c] + kept[c]), uint32_t(from[c] + kept[c]), uint32_t(kept[c]), 1, 1, uint32_t(c*each), 0};
            auto * record = b.in<Record>(RECORDS + size_t(c)*Rounds::RECORD);
            record->kept = uint32_t(kept[c]);
            for (int r = 0; r < each; ++r) {
                int place = -1;
                for (int i = 0; i < kept[c]; ++i) if (int(path[c][i]) == r) place = i;
                if (place >= 0) record->path[place] = uint32_t(r);
                b.inputs(inputs, c*each + r, place >= 0 ? from[c] + place : int(random()%unsigned(last)));
                b.in<Line>(LINES)[c*each + r] = {0, uint32_t(place >= 0 ? place : r), 0, 1};
            }
            b.in<Line>(NEXT_LINES)[c*each] = {uint32_t(tokens.x[from[c] + kept[c]]), 0, 0, 1};
        }
        b.in<Check>(CHECKS)[0] = b.in<Check>(NEXT)[0] = {uint32_t(chats*each), 0, 0, 0, 0, 1, 0, 0};
        b.e.checks = b.span(CHECKS); b.e.counts[0] = chats*each; b.e.counts[1] = b.e.counts[2] = each;
        std::vector<D::Memory *> list(both, both + chats);
        const double ms = b.run([&] { draft.guess(b.e, {b.span(CHECKS), b.span(LINES), b.span(RECORDS), b.span(NEXT), b.span(NEXT_LINES)}, each, list); });
        if (chats == 1) rounds.push_back(ms);
        for (int c = 0; c < chats; ++c) { ++trees; const bool same = !memcmp(b.in<Line>(NEXT_LINES) + c*each, expected.data() + c*each, sizeof(Line)*size_t(each)); if (!same && !wrong++) printf("round %d, chat %d of %d: other guesses than one by one\n", n, c, chats); }
    }
    printf("whole rounds with one and two chats: %d of %d trees as one by one\n", trees - wrong, trees);
    bad += wrong;
    for (int f = 0; f < last; f += ROWS) b.store(inputs, f, std::min(ROWS, last - f), memory);

    printf("store of 16 rows: %.3f ms\nround of one chat, 16 rows: %.2f ms\n", median(stores), median(rounds));
    // storing 16 rows, and a whole round (storing and the next guesses), with the clocks of a chip that works
    {
        std::vector<double> a, c; D::Places q;
        for (int i = 0; i <= repeats; ++i) {
            b.store(inputs, last - 16, 16, memory);
            b.prepare(last, int(tokens.x[last]), 16, memory, q);
            core::Places check; check.guests[0].rows = 16; check.lines = b.span(1024);
            const auto keep = [&] { b.e.checks = b.span(0); draft.store(b.e, check, {&memory}); };
            a.push_back(b.run([&] { for (int k = 0; k < 4; ++k) keep(); })/4);
            c.push_back(b.run([&] { for (int k = 0; k < 4; ++k) { keep(); b.e.checks = b.span(2048); b.e.chat(0); draft.pass(b.e, 16, q); } })/4);
        }
        printf("four times in one submission, %d stored: storing 16 rows %.2f ms, storing and a pass with 16 places %.2f ms\n", last, median(a), median(c));
    }
    std::map<int, std::vector<double>> times;
    for (int i = 0; i <= repeats; ++i) for (int count : {8, 16}) { D::Places p; b.prepare(last, int(tokens.x[last]), count, memory, p); const double ms = b.run([&] { b.e.chat(0); for (int k = 0; k < 4; ++k) draft.pass(b.e, count, p); })/4; if (i) times[count].push_back(ms); }
    for (auto & [count, v] : times) printf("pass with %2d places, %d stored: %.2f ms (%.2f to %.2f)\n", count, last, median(v), *std::min_element(v.begin(), v.end()), *std::max_element(v.begin(), v.end()));
    if (engine.trace) for (int count : {8, 16}) { b.pass(last, int(tokens.x[last]), count, memory); engine.times.clear(); for (int i = 0; i < 5; ++i) b.pass(last, int(tokens.x[last]), count, memory); printf("five passes with %d places:\n", count); engine.report(5); }
    printf("%s\n", bad ? "FAILED" : "finished");
    return bad > 0;
} }
