// Qwen4's parts for pieces of a prompt against the plain way, and their times.
//   t_qwen4_pieces compile                     every kernel of these ways
//   t_qwen4_pieces check MODEL TOKENS          real values: the text is read in pieces of 16 rows, and the mix gets what its layers got there. MODEL needs 4 layers at least
//   t_qwen4_pieces time MODEL [WAY]            all mixes of the file behind each other, pieces of 16 to 256 rows, against the way for 16 rows. Made-up values
// CORE_KERNELS as in t_core. TOKENS: as t_core_values writes them
#include "qwen4.h"
#include "model.h"
#include "qwen4/grams.h"
#include "qwen4/piece.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
using namespace core;
using qwen4::WIDTH, qwen4::STREAMS;

static constexpr int ALL = STREAMS*WIDTH;
static float * values(Span s) { return (float *) ((char *) s.buffer.contents + s.at); }
static const Way & way(const std::string & name) { for (const auto & w : ways()) if (name == w.name) return w; fail("no way %s", name.c_str()); }
// The best way for so many rows, as the engine would take it
static const Way & best(Engine & e, const core::Layer & l, int rows, const char * part = "qwen4.mix") { for (const auto & w : ways()) if (!strcmp(w.part, part) && rows >= w.from && rows <= w.to && w.fits(e.chip, l) && e.has(w)) return w; fail("no %s for %d rows", part, rows); }

static Tensor load(Engine & e, const File & file, const std::string & name) {
    const auto & p = file.tensors.at(name);
    Tensor t;
    t.type = p.type; std::copy(p.ne, p.ne + 3, t.ne);
    t.data = {e.room(p.bytes), 0};
    file.read(p, t.data.buffer.contents);
    return t;
}
static std::vector<qwen4::Layer> load(Engine & e, const File & file) {
    std::vector<qwen4::Layer> layers;
    for (int n = 0; file.tensors.count("blk." + std::to_string(n) + ".hc_attn_up.weight"); ++n) {
        qwen4::Layer l;
        l.number = n;
        for (const char * name : {"hc_attn_norm", "hc_attn_down_inject", "hc_attn_up", "hc_ffn_norm", "hc_ffn_down_inject", "hc_ffn_up"}) l.weights[name] = load(e, file, "blk." + std::to_string(n) + "." + name + ".weight");
        layers.push_back(l);
    }
    need(!layers.empty(), "the file has no layers with a mix");
    return layers;
}

struct Room {
    Span streams, added, owed, amount, next, input, input16, scratch, checks;
    explicit Room(Engine & e) {
        for (auto & [s, n] : std::initializer_list<std::pair<Span *, size_t>>{{&streams, ALL*4}, {&added, ALL*4}, {&owed, WIDTH*4}, {&amount, STREAMS*4}, {&next, STREAMS*4}, {&input, WIDTH*4}, {&input16, WIDTH*2}}) *s = {e.room(PIECE*n), 0};
        scratch = {e.room(4*core::Places::SCRATCH), 0}; checks = {e.room(4096), 0};
    }
    qwen4::Places places(bool second, bool half) const {
        qwen4::Places p;
        p.scratch = scratch; p.streams = streams; p.added = added; p.owed = owed; p.amount = amount; p.next = next; p.input = input; p.second = second;
        if (half) p.input16 = input16;
        return p;
    }
};
struct Step { const Way * way; const qwen4::Layer * layer; qwen4::Places places; int rows; std::vector<Check> checks = {}; };        // checks: of each chat, if the part has steps for one
// The steps one after another in one submission. Returns the GPU's seconds
static double run(Engine & e, const Room & room, const std::vector<Step> & steps) { @autoreleasepool {
    id<MTLCommandBuffer> cb = [e.queue commandBuffer];
    Encoder en;
    en.engine = &e; en.enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]; en.checks = room.checks;
    for (const auto & s : steps) {
        auto * check = (Check *) values(room.checks);           // all steps of a submission have the same numbers
        check[0] = Check{uint32_t(s.rows), 0, 0, 0, 0, 0, 0, 0};
        if (!s.checks.empty()) std::copy(s.checks.begin(), s.checks.end(), check + 1);
        en.counts[0] = s.rows; en.round = s.way->round;
        for (size_t i = 0; i < s.checks.size(); ++i) en.counts[i + 1] = int(s.checks[i].rows);
        en.chat(-1);
        s.way->encode(en, *s.layer, s.places, s.rows);
        en.wait();
    }
    [en.enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
    if (cb.error) fail("%s", cb.error.localizedDescription.UTF8String);
    return cb.GPUEndTime - cb.GPUStartTime;
} }

static double worst(const float * is, const float * should, int rows, int width, int & row) {
    double most = 0;
    for (int r = 0; r < rows; ++r) {
        double d = 0, s = 0;
        for (int i = 0; i < width; ++i) { const double a = is[r*width + i], b = should[r*width + i]; d += (a - b)*(a - b); s += b*b; }
        const double e = std::sqrt(d/s);
        if (!(e <= most)) { most = std::isfinite(e) ? e : 1e9; row = r; }
    }
    return most;
}

static int check_grams(Engine & e, const File & file, const std::vector<int32_t> & text, const std::vector<float> & streams, const std::vector<float> & owed);
// The shared products of piece.h with made-up inputs against the plain ones, both with the same FP16 inputs
static int check_products(Engine & e, const File & file) {
    std::mt19937 g(3); std::normal_distribution<float> nd;
    int bad = 0;
    for (const auto & [name, outputs] : std::vector<std::pair<const char *, int>>{{"blk.2.hc_ffn_down_inject.weight", 256}, {"blk.2.hc_ffn_up.weight", 0}, {"blk.1.ple_key.weight", 0}}) {
        Tensor w = load(e, file, name);
        if (outputs) w.ne[1] = outputs;
        const int inputs = int(w.ne[0]), to = int(w.ne[1]) + 64, from = inputs + 32;
        const bool wide = w.type == "BF16";
        const Span x = {e.room(size_t(PIECE)*size_t(from)*4), 0}, x16 = {e.room(size_t(PIECE)*size_t(from)*2), 0}, is = {e.room(size_t(PIECE)*size_t(to)*4), 0}, should = {e.room(size_t(PIECE)*size_t(to)*4), 0}, checks = {e.room(4096), 0};
        for (size_t i = 0; i < size_t(PIECE)*size_t(from); ++i) values(x)[i] = ((__fp16 *) values(x16))[i] = __fp16(nd(g));
        std::vector<float> whole; double top = 0; int other_bits = 0, wrong = 0;
        for (const int rows : {256, 255, 100, 64, 50, 32, 31, 24, 17, 16, 9, 8, 1}) @autoreleasepool {
            memset(is.buffer.contents, 0x7e, is.buffer.length);
            id<MTLCommandBuffer> cb = [e.queue commandBuffer];
            Encoder en;
            en.engine = &e; en.enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]; en.checks = checks;
            en.counts[0] = rows; en.round = PIECE;
            en.chat(-1);
            if (whole.empty()) product(en, "plain", w, x, from, should, to, PIECE);
            qwen4::piece_product(en, "piece", w, wide ? x : x16, from, is, to, rows, e.chip.unit);
            [en.enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
            if (cb.error) fail("%s", cb.error.localizedDescription.UTF8String);
            if (whole.empty()) whole.assign(values(is), values(is) + size_t(PIECE)*size_t(to));
            for (int i = 0; i < rows; ++i) {
                int row = 0; const double d = worst(values(is) + i*to, values(should) + i*to, 1, int(w.ne[1]), row);
                top = std::max(top, d); wrong += !(d <= 2e-3);
                other_bits += memcmp(values(is) + i*to, whole.data() + i*to, size_t(w.ne[1])*4) != 0;
                for (int n = int(w.ne[1]); n < to; ++n) wrong += ((const uint32_t *) values(is))[i*to + n] != 0x7e7e7e7e;
            }
            const int end = (rows + (e.chip.unit ? 15 : 7))/(e.chip.unit ? 16 : 8)*(e.chip.unit ? 16 : 8);
            for (size_t n = size_t(end)*size_t(to); n < size_t(PIECE)*size_t(to); ++n) wrong += ((const uint32_t *) values(is))[n] != 0x7e7e7e7e;
        }
        printf("product %-5s %d to %d: largest distance of a row from the plain one %.1e, %d values or rows wrong, %d rows with other bits than among 256\n", w.type.c_str(), inputs, int(w.ne[1]), top, wrong, other_bits);
        bad += wrong != 0;
    }
    return bad;
}
static int check(Engine & e, const char * path, const char * list) {
    FILE * f = fopen(list, "rb");
    if (!f) fail("cannot open %s", list);
    std::vector<int32_t> all(4096);
    all.resize(fread(all.data(), 4, all.size(), f)); fclose(f);
    need(all.size() > 2 && all.size() >= size_t(2 + all[1] + PIECE), "the text is too short");
    std::map<std::pair<std::string, int>, std::vector<float>> seen;
    {
        auto model = open_model(e, path, 512, false);
        auto chat = model->chat();
        model->watch = [&](const char * name, int layer, const float * v, int width) { if (layer < 1 || layer > 3 || !strcmp(name, "experts")) return; auto & to = seen[{name, layer}]; to.insert(to.end(), v, v + 16*width); };
        for (int at = 0; at < PIECE; at += 16) model->read(*chat, all.data() + 2 + all[1] + at, 16);
    }
    const auto taken = [&](const char * name, int layer, int width) -> const std::vector<float> & { const auto & v = seen[{name, layer}]; if (v.size() != size_t(PIECE)*size_t(width)) fail("%s of layer %d: %zu values", name, layer, v.size()); return v; };
    const File file(path);
    const auto layers = load(e, file);
    need(layers.size() > 3, "the file has fewer than 4 layers");
    const Way & plain = way("qwen4.mix.plain");
    Room room(e), other(e);
    const auto fill = [&](const Room & r) { for (Span s : {r.added, r.next, r.input, r.input16, r.scratch}) memset(s.buffer.contents, 0x7e, s.buffer.length); };
    // Three mixes in a row: before the experts of layer 2, before and behind the block of layer 3. Only the first one's amounts are made up
    std::mt19937 g(5); std::normal_distribution<float> nd;
    std::vector<float> streams = taken("l_last", 1, ALL), amount(PIECE*STREAMS);
    for (auto & a : amount) a = nd(g);
    int bad = 0, tests = 0, other_bits = 0;
    double top[4] = {};
    for (int mix = 0; mix < 3; ++mix) {
        const auto & l = layers[mix ? 3 : 2];
        const bool second = mix != 1;
        const auto & owed = mix == 0 ? taken("linear_attn_out", 2, WIDTH) : mix == 1 ? taken("ffn_out", 2, WIDTH) : taken("attn_output", 3, WIDTH);
        for (const Room * r : {&room, &other}) { memcpy(values(r->streams), streams.data(), streams.size()*4); memcpy(values(r->amount), amount.data(), amount.size()*4); memcpy(values(r->owed), owed.data(), owed.size()*4); }
        fill(room);
        run(e, room, {{&plain, &l, room.places(second, true), PIECE}});
        std::vector<float> whole;                                  // the input of all 256 rows, with the faster way
        for (const int rows : {256, 255, 190, 129, 128, 100, 64, 50, 33, 32, 31, 17}) for (const bool half : {true, false}) {
            const Way & w = best(e, l, rows);
            fill(other);
            run(e, other, {{&w, &l, other.places(second, half), rows}});
            if (whole.empty()) whole.assign(values(other.input), values(other.input) + size_t(rows)*WIDTH);
            else for (int i = 0; i < rows; ++i) other_bits += memcmp(whole.data() + i*WIDTH, values(other.input) + i*WIDTH, WIDTH*4) != 0;
            std::vector<float> wide(size_t(rows)*WIDTH);
            if (half) for (size_t i = 0; i < wide.size(); ++i) wide[i] = ((const __fp16 *) values(other.input16))[i];
            int at[4] = {};
            const double far[4] = {worst(values(other.added), values(room.added), rows, ALL, at[0]), worst(values(other.next), values(room.next), rows, STREAMS, at[1]), worst(values(other.input), values(room.input), rows, WIDTH, at[2]),
                half ? worst(wide.data(), values(room.input), rows, WIDTH, at[3]) : 0};
            const bool untouched = half || *(const uint32_t *) values(other.input16) == 0x7e7e7e7e;
            bool good = untouched && far[0] <= 1e-6;
            for (int i = 0; i < 4; ++i) { top[i] = std::max(top[i], far[i]); good &= far[i] <= w.error; }
            ++tests; bad += !good;
            if (!good) printf("WRONG: mix %d, %d rows, %s%s: streams %.1e@%d, amounts %.1e@%d, input %.1e@%d, in FP16 %.1e@%d\n", mix, rows, w.name, untouched ? "" : ", wrote FP16 that nobody asked for", far[0], at[0], far[1], at[1], far[2], at[2], far[3], at[3]);
        }
        streams.assign(values(room.added), values(room.added) + size_t(PIECE)*ALL);
        amount.assign(values(room.next), values(room.next) + size_t(PIECE)*STREAMS);
        // the model went on with the same streams, up to the made-up amounts at the start
    }
    printf("mix: %d tests, %d wrong. Largest distance of a row from the plain way: streams %.1e, amounts %.1e, input %.1e, in FP16 %.1e. Rows with other bits than among 256: %d\n", tests, bad, top[0], top[1], top[2], top[3], other_bits);
    return bad + check_products(e, file) + check_grams(e, file, all, taken("l_last", 1, ALL), taken("ffn_out", 1, WIDTH));
}

// The n-gram layer. Its weights are in layer 1
struct Grams {
    qwen4::Layer l;
    Span lines, grams, windows[2][3];           // windows: [chat][the rows before, the plain way's, the tested way's]
    Grams(Engine & e, const File & file) {
        l.number = 1;
        for (const char * name : {"ple_key", "ple_value", "ple_norm_key", "ple_norm_query", "ple_norm_conv", "ple_conv1d"}) l.weights[name] = load(e, file, std::string("blk.1.") + name + ".weight");
        lines = {e.room(PIECE*sizeof(Line)), 0}; grams = {e.room(size_t(PIECE)*WIDTH*4), 0};
        for (auto & c : windows) for (auto & w : c) w = {e.room(size_t(qwen4::GRAMS + PIECE)*ALL*4), 0};
    }
};
// `counts`: rows of each chat. which: 1 the plain way's window, 2 the tested way's
static Step gram_step(const Way & w, Grams & g, const Room & room, const std::vector<int> & counts, bool open, bool tree, int kept, int which, std::vector<qwen4::Keep> & keep) {
    Step s{&w, &g.l, room.places(false, false), 0};
    s.places.grams = g.grams; s.places.lines = g.lines; s.places.chats = int(counts.size());
    keep.assign(counts.size(), {});
    auto * lines = (Line *) values(g.lines);
    for (size_t c = 0; c < counts.size(); ++c) {
        const int n = counts[c], turn = int(c)%2;
        keep[c].grams[1 - turn] = g.windows[c][0]; keep[c].grams[turn] = g.windows[c][which];
        Guest guest; guest.row = s.rows; guest.rows = n; guest.tokens = 100 + n; guest.turn = turn; guest.tree = tree;
        s.places.guests[c] = guest;
        s.checks.push_back(Check{uint32_t(n), 100, 100, uint32_t(kept), uint32_t(turn), open, uint32_t(s.rows), 0});
        for (int i = 0; i < n; ++i) lines[s.rows + i] = Line{0, uint32_t(i), uint32_t(tree ? i*2/3 : i ? i - 1 : 0), 0};
        s.rows += n;
    }
    s.places.keep = keep.data();
    return s;
}
static int check_grams(Engine & e, const File & file, const std::vector<int32_t> & text, const std::vector<float> & streams, const std::vector<float> & owed) {
    Grams g(e, file);
    qwen4::Grams(file).rows(text.data(), 2 + size_t(text[1]) + 100, PIECE, values(g.grams));
    Room room(e), other(e);
    std::mt19937 luck(9); std::normal_distribution<float> nd;
    for (auto & w : g.windows) for (size_t i = 0; i < w[0].buffer.length/4; ++i) values(w[0])[i] = nd(luck);
    for (const Room * r : {&room, &other}) memcpy(values(r->streams), streams.data(), streams.size()*4);
    for (int i = 0; i < PIECE*STREAMS; ++i) values(room.amount)[i] = values(other.amount)[i] = nd(luck);
    struct Case { std::vector<int> counts; bool open, tree; int kept; };
    int bad = 0, tests = 0, other_bits = 0; double top[2] = {};
    std::vector<float> whole;
    for (const Case & c : std::vector<Case>{{{256}, false, false, 0}, {{255}, false, false, 0}, {{190}, false, false, 5}, {{129}, false, false, 0}, {{100}, false, false, 16}, {{64}, false, false, 0}, {{50}, false, false, 0}, {{33}, false, false, 1}, {{32}, false, false, 0},
            {{17}, false, false, 7}, {{16}, false, false, 0}, {{13}, false, false, 3}, {{9}, false, false, 0}, {{5}, false, false, 2}, {{1}, false, false, 0}, {{8}, true, false, 4}, {{1}, true, false, 1}, {{16}, true, true, 6}, {{8, 8}, true, true, 3}, {{3, 11}, true, false, 2}}) {
        std::vector<qwen4::Keep> k1, k2;
        for (const Room * r : {&room, &other}) { memcpy(values(r->owed), owed.data(), owed.size()*4); for (Span s : {r->added, r->scratch}) memset(s.buffer.contents, 0x7e, s.buffer.length); }
        for (auto & w : g.windows) for (int i : {1, 2}) memset(w[i].buffer.contents, 0x7e, w[i].buffer.length);
        int rows = 0; for (int n : c.counts) rows += n;
        const Way & w = best(e, g.l, rows, "qwen4.ngram");
        run(e, room, {gram_step(way("qwen4.ngram.plain"), g, room, c.counts, c.open, c.tree, c.kept, 1, k1)});
        run(e, other, {gram_step(w, g, other, c.counts, c.open, c.tree, c.kept, 2, k2)});
        int at[2] = {}; double far[2] = {worst(values(other.added), values(room.added), rows, ALL, at[0]), 0};
        bool clean = !memcmp(values(other.owed), values(room.owed), size_t(PIECE)*WIDTH*4);              // zero for these rows, and nothing behind them
        for (size_t i = 0; i < c.counts.size(); ++i) {
            const int n = c.open ? qwen4::GRAMS + c.counts[i] : qwen4::GRAMS;
            int row = 0; const double d = worst(values(g.windows[i][2]), values(g.windows[i][1]), n, ALL, row);
            if (d > far[1]) { far[1] = d; at[1] = row; }
            const auto * behind = (const uint32_t *) values(g.windows[i][2]);
            for (size_t x = size_t(qwen4::GRAMS + ROWS)*ALL; x < size_t(qwen4::GRAMS + PIECE)*ALL; ++x) clean &= behind[x] == 0x7e7e7e7e;       // the chat has no more room
        }
        // the same rows with the same rows before them have to get the same bits, whatever the piece's length is
        if (whole.empty()) whole.assign(values(other.added), values(other.added) + size_t(rows)*ALL);
        else if (c.kept == 0 && !c.open) for (int i = 0; i < rows; ++i) other_bits += memcmp(whole.data() + i*ALL, values(other.added) + i*ALL, ALL*4) != 0;
        const bool good = clean && far[0] <= w.error && far[1] <= w.error;
        top[0] = std::max(top[0], far[0]); top[1] = std::max(top[1], far[1]);
        ++tests; bad += !good;
        if (!good) printf("WRONG: n-grams, %d rows of %zu chats, open %d, tree %d, %s%s: streams %.1e@%d, window %.1e@%d\n", rows, c.counts.size(), c.open, c.tree, w.name, clean ? "" : ", wrote where it must not", far[0], at[0], far[1], at[1]);
    }
    printf("n-grams: %d tests, %d wrong. Largest distance of a row from the plain way: streams %.1e, window %.1e. Rows with other bits than among 256: %d\n", tests, bad, top[0], top[1], other_bits);
    return bad;
}
static void time_grams(Engine & e, const File & file, const Room & room) {
    Grams g(e, file);
    std::mt19937 luck(9); std::normal_distribution<float> nd;
    for (Span s : {g.windows[0][0], g.grams}) for (size_t i = 0; i < s.buffer.length/4; ++i) values(s)[i] = nd(luck);
    const std::vector<int> sizes = {1, 4, 8, 16, 32, 50, 64, 128, 190, 256};
    std::map<int, std::vector<double>> ms[2];
    std::vector<qwen4::Keep> keep;
    for (int turn = 0; turn < 10; ++turn) for (size_t i = 0; i < sizes.size(); ++i) for (int k = 0; k < 2; ++k) {
        const int rows = sizes[turn%2 ? sizes.size() - 1 - i : i], plain = (k + turn)%2;
        if (plain && rows > ROWS) continue;
        const Step s = gram_step(plain ? way("qwen4.ngram.plain") : best(e, g.l, rows, "qwen4.ngram"), g, room, {rows}, false, false, 0, 2, keep);
        const double t = run(e, room, std::vector<Step>(8, s))*1e3/8;
        if (turn) ms[plain][rows].push_back(t);
    }
    const auto mid = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size()/2]; };
    printf("the n-gram layer, 8 times behind each other, middle of 9 turns\n");
    for (auto & [rows, v] : ms[0]) { printf("%4d rows  %-24s %8.3f ms", rows, best(e, g.l, rows, "qwen4.ngram").name, mid(v)); if (rows <= ROWS) printf("   plain %.3f ms", mid(ms[1][rows])); puts(""); }
}

static void times(Engine & e, const char * path, const char * only) {
    const File file(path);
    const auto layers = load(e, file);
    Room room(e);
    std::mt19937 g(5); std::normal_distribution<float> nd;
    std::vector<float> noise(1 << 20);
    for (auto & x : noise) x = nd(g);
    for (Span s : {room.streams, room.owed, room.amount}) for (size_t i = 0; i < s.buffer.length/4; ++i) values(s)[i] = noise[(i*7 + i/1000003)%noise.size()];
    printf("%zu mixes behind each other, middle of 9 turns (best)\n", 2*layers.size());
    std::map<int, std::vector<double>> ms;
    const std::vector<int> sizes = {1, 16, 32, 50, 64, 128, 190, 256};
    for (int turn = 0; turn < 10; ++turn) for (size_t i = 0; i < sizes.size(); ++i) {
        const int rows = sizes[turn%2 ? sizes.size() - 1 - i : i];
        std::vector<Step> steps;
        for (const auto & l : layers) for (int second = 0; second < 2; ++second) steps.push_back({only && rows > ROWS ? &way(only) : &best(e, l, rows), &l, room.places(second, true), rows});
        const double s = run(e, room, steps)*1e3/double(steps.size());
        if (turn) ms[rows].push_back(s);
    }
    for (auto & [rows, v] : ms) {
        std::sort(v.begin(), v.end());
        printf("%4d rows  %-24s %8.3f ms a mix (%.3f)  %7.2f us a row  81 mixes: %6.1f us a token\n", rows, only && rows > ROWS ? only : best(e, layers[0], rows).name, v[v.size()/2], v[0], v[v.size()/2]*1e3/rows, v[v.size()/2]*1e3/rows*81);
    }
    if (!getenv("CORE_TRACE")) { if (file.tensors.count("blk.1.ple_key.weight")) time_grams(e, file, room); return; }
    e.times.clear();
    e.trace = true;
    std::vector<Step> steps;
    for (const auto & l : layers) for (int second = 0; second < 2; ++second) steps.push_back({only ? &way(only) : &best(e, l, PIECE), &l, room.places(second, true), PIECE});
    for (int i = 0; i < 5; ++i) run(e, room, steps);
    printf("steps of a mix with %d rows, each alone\n", PIECE);
    e.report(5*int(steps.size()));
}

int main(int argc, char ** argv) { @autoreleasepool {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    const std::string what = argc > 1 ? argv[1] : "";
    need((what == "compile" && argc == 2) || (what == "check" && argc == 4) || (what == "time" && argc >= 3), "usage: t_qwen4_pieces compile | check MODEL TOKENS | time MODEL [WAY]");
    std::vector<std::string> folders;
    for (std::string all = getenv("CORE_KERNELS") ? getenv("CORE_KERNELS") : ""; !all.empty();) { const auto at = all.find(':'); folders.push_back(all.substr(0, at)); all = at == std::string::npos ? "" : all.substr(at + 1); }
    Engine e(folders);
    printf("%s, %s\n", e.chip.device.name.UTF8String, what.c_str());
    int bad = 0;
    if (what == "compile") {
        for (const auto & w : ways()) if (!strncmp(w.part, "qwen4.", 6) && w.to > ROWS) {
            if (!e.has(w)) { printf("%s has no kernels\n", w.name); ++bad; continue; }
            for (const auto & f : w.functions) { const auto p = e.pipeline(f, 32); printf("%-24s %-24s at most %4lu threads, %5lu bytes for a group\n", w.name, f.c_str(), (unsigned long) p.maxTotalThreadsPerThreadgroup, (unsigned long) p.staticThreadgroupMemoryLength); }
        }
    } else if (what == "check") bad = check(e, argv[2], argv[3]);
    else times(e, argv[2], argc > 3 ? argv[3] : nullptr);
    puts(bad ? "NOT good" : "good");
    return bad != 0;
} }
