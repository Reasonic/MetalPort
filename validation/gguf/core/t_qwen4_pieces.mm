// Qwen4's parts for pieces of a prompt against the plain way, and their times.
//   t_qwen4_pieces compile                     every kernel of these ways
//   t_qwen4_pieces check MODEL TOKENS          real values: the text is read in pieces of 16 rows, and the mix gets what its layers got there. MODEL needs 4 layers at least
//   t_qwen4_pieces time MODEL [WAY]            all mixes of the file behind each other, pieces of 16 to 256 rows, against the way for 16 rows. Made-up values
// CORE_KERNELS as in t_core. TOKENS: as t_core_values writes them
#include "qwen4.h"
#include "model.h"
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
static const Way & best(Engine & e, const qwen4::Layer & l, int rows) { for (const auto & w : ways()) if (!strcmp(w.part, "qwen4.mix") && rows >= w.from && rows <= w.to && w.fits(e.chip, l) && e.has(w)) return w; fail("no mix for %d rows", rows); }

static std::vector<qwen4::Layer> load(Engine & e, const File & file) {
    std::vector<qwen4::Layer> layers;
    for (int n = 0; file.tensors.count("blk." + std::to_string(n) + ".hc_attn_up.weight"); ++n) {
        qwen4::Layer l;
        l.number = n;
        for (const char * name : {"hc_attn_norm", "hc_attn_down_inject", "hc_attn_up", "hc_ffn_norm", "hc_ffn_down_inject", "hc_ffn_up"}) {
            const auto & p = file.tensors.at("blk." + std::to_string(n) + "." + name + ".weight");
            Tensor t;
            t.type = p.type; std::copy(p.ne, p.ne + 3, t.ne);
            t.data = {e.room(p.bytes), 0};
            file.read(p, t.data.buffer.contents);
            l.weights[name] = t;
        }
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
struct Step { const Way * way; const qwen4::Layer * layer; qwen4::Places places; int rows; };
// The steps one after another in one submission. Returns the GPU's seconds
static double run(Engine & e, const Room & room, const std::vector<Step> & steps) { @autoreleasepool {
    id<MTLCommandBuffer> cb = [e.queue commandBuffer];
    Encoder en;
    en.engine = &e; en.enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]; en.checks = room.checks;
    for (const auto & s : steps) {
        *(Check *) values(room.checks) = Check{uint32_t(s.rows), 0, 0, 0, 0, 0, 0, 0};           // all steps of a submission have the same number of rows
        en.counts[0] = s.rows; en.round = s.way->round;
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
    return bad;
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
    const std::vector<int> sizes = {16, 32, 64, 128, 256};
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
    if (!getenv("CORE_TRACE")) return;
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
