// t_qwen4_experts_long CORE_FOLDER MODEL.gguf TOKENS [ROWS,ROWS...]: Qwen4's experts for a piece of a prompt (qwen4/experts_long.mm) against the plain way, on the real inputs of every layer that MODEL has (a file
// of the first 4 layers is enough). TOKENS: a file of t_core_values (.tokens).
// The text is read in sets of 16 rows with the plain way, and each layer's inputs, outputs and choices are kept. Then each number of rows goes through the long way alone: every row's output is compared, and the
// same piece has to give the same bits again. Times: all layers in one submission, in turns with today's way in sets of 16 rows. LONG_STEPS=1: also the time of every step.
// Ends with 1 if a row is further from the plain one than the way allows, if a piece gives other bits the second time, or if an expert is missing.
#include "../../../metalport/gguf/core/model.h"
#include "../../../metalport/gguf/core/qwen4.h"
#include "../../../metalport/gguf/core/engine.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <unistd.h>

using namespace core;
constexpr int MOST = WIDEST, W = qwen4::WIDTH, C = qwen4::CHOSEN;
struct Caught { const core::Layer * layer = nullptr; Span in, out, chosen; };
static std::map<int, Caught> caught;
static Engine * the_engine;
static const Way * way(const char * name) { for (const auto & w : ways()) if (!strcmp(w.name, name)) return &w; fail("there is no way %s", name); }
static const char * const KERNEL = R"(
kernel void t_long_copy(device const uint * from [[buffer(1)]], device uint * to [[buffer(2)]], constant uint & n [[buffer(30)]], uint i [[thread_position_in_grid]]) { if (i < n) to[i] = from[i]; }
)";
static void copy(Encoder & e, Span from, Span to, int n) { e.step("copy", "t_long_copy", {from, to}, MTLSizeMake(size_t(n + 255)/256, 1, 1), MTLSizeMake(256, 1, 1), uint32_t(n)); }
// The plain way, which also keeps what goes in and out
static const Register catcher{{"qwen4.experts", "qwen4.experts.caught", false, 1, ROWS, false, {}, {"t_long_copy"}, [](const Chip &, const core::Layer &) { return true; },
    [](Encoder & e, const core::Layer & l, const core::Places & places, int rows) {
        const auto & p = static_cast<const qwen4::Places &>(places);
        auto & c = caught[l.number];
        if (!c.layer) c = {&l, {the_engine->room(size_t(MOST)*W*4)}, {the_engine->room(size_t(MOST)*W*4)}, {the_engine->room(size_t(MOST)*C*4)}};
        const size_t at = size_t(p.guests[0].tokens - rows);        // tokens: with these rows
        if (at + size_t(rows) > MOST) return way("qwen4.experts.plain")->encode(e, l, places, rows);           // kernels are also prepared for chats that don't exist
        copy(e, p.input, c.in + at*W*4, rows*W);
        way("qwen4.experts.plain")->encode(e, l, places, rows);
        e.wait();
        copy(e, p.owed, c.out + at*W*4, rows*W); copy(e, p.chosen, c.chosen + at*C*4, rows*C);
    }, 1}};

template<class T> static T * of(const Span & s) { return (T *) ((char *) s.buffer.contents + s.at); }
static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size()/2]; }

int main(int argc, char ** argv) { @autoreleasepool {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    if (argc < 4) fail("usage: CORE_FOLDER MODEL.gguf TOKENS [ROWS,ROWS...]");
    setenv("CORE_ONLY", "qwen4.experts.caught,qwen4.experts.plain", 1);
    const std::string own = std::string(NSTemporaryDirectory().UTF8String) + "t_long." + std::to_string(getpid());
    [NSFileManager.defaultManager createDirectoryAtPath:@(own.c_str()) withIntermediateDirectories:YES attributes:nil error:nil];
    std::ofstream(own + "/t_long.metal") << KERNEL;
    Engine engine({argv[1], own});
    the_engine = &engine;
    std::vector<int32_t> tokens;
    { std::ifstream f(argv[3], std::ios::binary | std::ios::ate); need(bool(f), "the file of tokens is missing"); tokens.resize(size_t(f.tellg())/4); f.seekg(0); f.read((char *) tokens.data(), std::streamsize(tokens.size()*4)); }
    const int32_t * text = tokens.data() + 2 + tokens[1];
    need(tokens.size() >= size_t(2 + tokens[1] + MOST), "the text is too short");
    auto model = open_model(engine, argv[2], 2*MOST, false);
    model->watch = [](const char *, int, const float *, int) {};           // or the last layer would only see the rows whose scores are wanted
    auto chat = model->chat();
    model->read(*chat, text, MOST);
    need(!caught.empty() && chat->stored == MOST, "nothing was kept");
    const Way * lengthy = way("qwen4.experts.long"), * today = way("qwen4.experts.four");
    need(engine.has(*lengthy) && engine.has(*today), "a way has no kernels here");
    printf("%s, %zu layers, %d tokens\n", engine.chip.device.name.UTF8String, caught.size(), MOST);

    std::vector<int> sizes;
    if (argc > 4) for (const char * c = argv[4]; *c; c += *c == ',') sizes.push_back(int(strtol(c, (char **) &c, 10)));
    else sizes = {17, 32, 50, 64, 128, 190, 256, 512, 1024};
    std::map<int, Span> half;
    for (auto & [number, c] : caught) {
        need(lengthy->fits(engine.chip, *c.layer), "the long way doesn't fit this layer");
        half[number] = {engine.room(size_t(MOST)*W*2)};
        for (size_t i = 0; i < size_t(MOST)*W; ++i) of<__fp16>(half[number])[i] = __fp16(of<float>(c.in)[i]);
    }
    const Span scratch = {engine.room(128 << 20)}, out = {engine.room(size_t(MOST)*W*4*caught.size())}, chosen = {engine.room(size_t(MOST)*C*4*caught.size())}, checks = {engine.room(size_t(MOST/ROWS + 2)*2*sizeof(Check))};
    // one submission with all layers: the long way with n rows, or today's in sets of 16
    const auto run = [&](const Way & w, int n) { @autoreleasepool {
        id<MTLCommandBuffer> cb = [engine.queue commandBuffer];
        Encoder e; e.engine = &engine;
        if (!engine.trace) { e.enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]; [e.enc waitForFence:engine.fence]; }
        const int set = &w == lengthy ? n : ROWS;
        size_t layer = 0;
        for (auto & [number, c] : caught) {
            for (int from = 0, i = 0; from < n; from += set, ++i) {
                const int rows = std::min(set, n - from);
                auto * check = of<Check>(checks) + 2*i;
                check[0] = check[1] = Check{uint32_t(rows), uint32_t(from), uint32_t(from), 0, 0, 0, 0, 0};
                qwen4::Places p;
                p.scratch = scratch; p.chats = 1; p.guests[0] = {0, rows, from + rows, 0, false};
                p.input = c.in + size_t(from)*W*4; p.input16 = half[number] + size_t(from)*W*2; p.owed = out + (layer*MOST + size_t(from))*W*4; p.chosen = chosen + (layer*MOST + size_t(from))*C*4;
                e.checks = e.check = checks + size_t(2*i)*sizeof(Check);
                e.rows = rows; e.round = w.round; e.bound = false;
                w.encode(e, *c.layer, p, rows);
                e.wait();
            }
            ++layer;
        }
        if (engine.trace) return 0.0;
        [e.enc updateFence:engine.fence]; [e.enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if (cb.error) fail("%s", cb.error.localizedDescription.UTF8String);
        return (cb.GPUEndTime - cb.GPUStartTime)*1e6/double(caught.size());
    } };

    bool good = true;
    printf("rows   us a layer: long, best   today, best   a row: long   today     furthest row, mean     rows with other experts   the same bits again\n");
    for (int n : sizes) {
        need(n > ROWS && n <= MOST, "a piece has 17 to 1,024 rows");
        engine.ready->touch();
        const size_t values = size_t(MOST)*W*caught.size();
        std::fill(of<float>(out), of<float>(out) + values, NAN); std::fill(of<int32_t>(chosen), of<int32_t>(chosen) + size_t(MOST)*C*caught.size(), -1);
        run(*lengthy, n);
        const std::vector<float> first(of<float>(out), of<float>(out) + values);
        double most = 0, sum = 0; int other = 0; size_t layer = 0;
        for (auto & [number, c] : caught) {
            for (int r = 0; r < n; ++r) {
                const float * is = first.data() + (layer*MOST + size_t(r))*W, * should = of<float>(c.out) + size_t(r)*W;
                double off = 0, all = 0;
                for (int i = 0; i < W; ++i) { off += std::pow(double(is[i]) - should[i], 2); all += std::pow(double(should[i]), 2); }
                const double far = std::sqrt(off/all);
                const int32_t * x = of<int32_t>(chosen) + (layer*MOST + size_t(r))*C, * y = of<int32_t>(c.chosen) + size_t(r)*C;
                std::vector<int32_t> a(x, x + C), b(y, y + C);
                std::sort(a.begin(), a.end()); std::sort(b.begin(), b.end());
                if (a != b) { ++other; continue; }          // then the values have to differ
                most = std::isfinite(far) ? std::max(most, far) : INFINITY; sum += far;
            }
            ++layer;
        }
        std::vector<double> now, old;
        for (int i = 0; i < 18; ++i) for (int k = 0; k < 2; ++k) { const bool mine = (i + k)%2; const double t = run(mine ? *lengthy : *today, n); if (i > 2) (mine ? now : old).push_back(t); }
        run(*lengthy, n);
        bool equal = true;
        for (size_t k = 0; k < caught.size(); ++k) equal &= !memcmp(first.data() + k*MOST*W, of<float>(out) + k*MOST*W, size_t(n)*W*4);
        const int pairs = n*int(caught.size());
        // FP16 inputs can turn a choice between two experts that are nearly level, so a few rows may have other ones
        const bool ok = equal && most <= lengthy->error && other <= pairs/50 + 1;
        good &= ok;
        printf("%4d   %8.0f %8.0f   %8.0f %8.0f   %8.2f %8.2f     %.1e, %.1e     %d of %d     %s%s\n", n, median(now), *std::min_element(now.begin(), now.end()), median(old), *std::min_element(old.begin(), old.end()), median(now)/n, median(old)/n,
            most, sum/std::max(1, pairs - other), other, pairs, equal ? "yes" : "NO", ok ? "" : "   WRONG");
    }
    if (getenv("LONG_STEPS")) {
        engine.trace = true;
        for (int n : sizes) {
            for (int i = 0; i < 2; ++i) run(*lengthy, n);
            engine.times.clear();
            for (int i = 0; i < 12; ++i) run(*lengthy, n);
            printf("%4d rows, each step alone, us a layer:", n);
            for (const auto & [name, t] : engine.times) printf("  %s %.0f", name.c_str(), t.first*1e6/12/double(caught.size()));
            printf("\n");
        }
    }
    printf("%s\n", good ? "good" : "NOT GOOD");
    return good ? 0 : 1;
} }
