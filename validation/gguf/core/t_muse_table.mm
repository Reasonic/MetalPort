// t_muse_table CORE MODEL [THEN]: muse.table with the model's real weights in the order q4.tiles16 against the processor, and its time.
// CORE: metalport/gguf/core. THEN: a folder with the kernels of t_muse_feed.metal, for the time of the order before and of only reading. COMPILE=1 only makes the
// kernels. Build: clang++ -O2 -std=c++20 -fobjc-arc -framework Foundation -framework Metal -framework IOKit -framework Accelerate t_muse_table.mm CORE/{engine,resident,file,q4_tiles16}.mm CORE/muse/table.mm
#define ACCELERATE_NEW_LAPACK
#include <Accelerate/Accelerate.h>
#include "../../../metalport/gguf/core/muse.h"
#include "../../../metalport/gguf/core/engine.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <random>
using namespace core;
using muse::WIDTH, muse::TOKENS;

static double now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char ** argv) { @autoreleasepool {
    if (argc < 3) return 2;
    std::vector<std::string> folders = {argv[1], std::string(argv[1]) + "/muse"};
    if (argc > 3) folders.push_back(argv[3]);
    Engine engine(folders);
    printf("%s\n", engine.chip.device.name.UTF8String);
    const auto found = std::find_if(ways().begin(), ways().end(), [](const Way & w) { return !strcmp(w.name, "muse.table.tiles"); });
    need(found != ways().end() && engine.has(*found), "the way is not there");
    const Way & way = *found;
    const int all[] = {1, 2, 3, 4, 7, 8, 9, 12, 16};
    for (int n : all) { const auto p = engine.pipeline(n > 8 ? "muse_table_16" : "muse_table_8", n); need(p.maxTotalThreadsPerThreadgroup >= 256, "too few threads"); }
    puts("compiles");
    if (getenv("COMPILE")) return 0;

    // the weights
    File file(argv[2]);
    const auto & place = file.tensors.at("output.weight");
    muse::Layer layer;
    layer.number = -1;
    Tensor t; t.type = place.type; t.ne[0] = place.ne[0]; t.ne[1] = place.ne[1]; t.order = "q4.tiles16";
    std::vector<uint8_t> bytes(place.bytes), back(place.bytes);
    file.read(place, bytes.data());
    const auto & o = *std::find_if(orders().begin(), orders().end(), [&](const Order & x) { return t.order == x.name; });
    double at = now();
    need(o.fits(t, bytes.data()), "the order does not fit the file");
    const double looked = now() - at;
    t.data.buffer = engine.room(o.bytes(t));
    at = now();
    o.make(engine.chip, t, bytes.data(), (uint8_t *) t.data.buffer.contents);
    const double made = now() - at;
    o.back(engine.chip, t, (const uint8_t *) t.data.buffer.contents, back.data());
    need(back == bytes, "the order loses something");
    printf("the order holds every byte of the file. %.0f MB: looked at in %.0f ms, made in %.0f ms\n", bytes.size()/1e6, looked, made);
    layer.weights["output"] = t;
    need(way.fits(engine.chip, layer), "the way does not fit");

    // inputs as a norm writes them, and the right scores in double precision
    muse::Places p;
    p.input16 = {engine.room(size_t(ROWS)*WIDTH*2)}; p.factor = {engine.room(ROWS*4)}; p.sums = {engine.room(ROWS*(WIDTH/256)*4)};
    p.scores = {engine.room(size_t(ROWS)*TOKENS*4)}; p.scratch = {engine.room(core::Places::SCRATCH)};
    std::vector<float> norm(WIDTH);
    { const auto & n = file.tensors.at("output_norm.weight"); need(n.bytes == WIDTH*4, "the norm"); file.read(n, norm.data()); }
    std::vector<double> x(size_t(ROWS)*WIDTH), right(size_t(ROWS)*TOKENS);
    std::mt19937 random(1);
    std::normal_distribution<float> normal;
    __fp16 * half = (__fp16 *) p.input16.buffer.contents;
    for (int r = 0; r < ROWS; ++r) {
        double square = 0, top = 0;
        double * v = &x[size_t(r)*WIDTH];
        for (int i = 0; i < WIDTH; ++i) { v[i] = normal(random); square += v[i]*v[i]; }
        for (int i = 0; i < WIDTH; ++i) { v[i] = float(v[i]/std::sqrt(square/WIDTH)*norm[size_t(i)]); top = std::max(top, std::abs(v[i])); }
        const float factor = float(std::exp2(std::ceil(std::log2(top))));
        ((float *) p.factor.buffer.contents)[r] = factor;
        for (int i = 0; i < WIDTH; ++i) { half[r*WIDTH + i] = __fp16(v[i]/factor); ((float *) p.sums.buffer.contents)[r*(WIDTH/256) + i/256] += float(half[r*WIDTH + i]); }
    }
    double * const R = right.data();
    const double * const X = x.data();
    const uint8_t * const B = bytes.data();
    dispatch_apply(TOKENS, DISPATCH_APPLY_AUTO, ^(size_t m) {
        double w[WIDTH];
        for (int k = 0; k < WIDTH; ++k) {
            const uint8_t * b = B + (m*(WIDTH/256) + size_t(k/256))*144;
            __fp16 d[2];
            memcpy(d, b, 4);
            w[k] = double(d[0])*(b[4] & 63)*(b[16 + k%256/64*32 + k%32] >> (k%64/32*4) & 15) - double(d[1])*(b[8] & 63);
        }
        for (int r = 0; r < ROWS; ++r) vDSP_dotprD(w, 1, X + size_t(r)*WIDTH, 1, R + size_t(r)*TOKENS + m, WIDTH);
    });
    bytes.clear(); bytes.shrink_to_fit(); back.clear(); back.shrink_to_fit();

    // the order before, for its time: each row's codes in one run, then its pairs
    struct Sizes { int inputs, outputs; } sizes = {WIDTH, TOKENS};
    const bool then = engine.where.count("then_product_8"), reading = engine.where.count("only_read");
    Span compact, out{engine.room(size_t(ROWS)*TOKENS*4)};
    if (then) {
        compact.buffer = engine.room(size_t(TOKENS)*(WIDTH/256)*132);
        uint8_t * to = (uint8_t *) compact.buffer.contents;
        std::vector<uint8_t> again(place.bytes);
        o.back(engine.chip, t, (const uint8_t *) t.data.buffer.contents, again.data());
        const uint8_t * from = again.data();
        dispatch_apply(TOKENS, DISPATCH_APPLY_AUTO, ^(size_t m) { for (size_t b = 0; b < WIDTH/256; ++b) {
            const uint8_t * f = from + (m*(WIDTH/256) + b)*144;
            uint8_t * row = to + m*(WIDTH/256)*132;
            __fp16 d[2];
            memcpy(d, f, 4);
            d[1] = __fp16(float(d[1])*(f[8] & 63));
            memcpy(row + b*128, f + 16, 128); memcpy(row + WIDTH/256*128 + b*4, d, 4);
        } });
    }

    bool bad = false;
    const Span check{engine.room(sizeof(Check))};
    auto run = [&](int rows, auto encode) {
        ((Check *) check.buffer.contents)->rows = uint32_t(rows);
        id<MTLCommandBuffer> b = [engine.queue commandBuffer];
        Encoder e;
        e.engine = &engine; e.enc = [b computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]; e.check = e.checks = check; e.rows = rows;
        for (int i = 0; i < 3; ++i) { encode(e); e.wait(); }
        [e.enc endEncoding]; [b commit]; [b waitUntilCompleted];
        if (b.error) fail("%s", b.error.localizedDescription.UTF8String);
        return (b.GPUEndTime - b.GPUStartTime)*1e6/3;
    };
    const MTLSize groups = MTLSizeMake(TOKENS/16, 1, 1), threads = MTLSizeMake(256, 1, 1);
    for (int rows : all) {
        auto mine = [&](Encoder & e) { way.encode(e, layer, p, rows); };
        for (bool raw : {false, true}) {
            p.raw = raw;
            float * scores = (float *) p.scores.buffer.contents;
            for (size_t i = 0; i < size_t(ROWS)*TOKENS; ++i) scores[i] = 12345;
            run(rows, mine);
            double worst = 0, largest = 0;
            int other = 0;
            for (int r = 0; r < rows; ++r) {
                double square = 0, off = 0;
                size_t best = 0, got = 0;
                for (size_t i = 0; i < TOKENS; ++i) {
                    const size_t n = size_t(r)*TOKENS + i;
                    const double want = raw ? right[n] : muse::CAP*std::tanh(right[n]*(double(muse::SCALE)/muse::CAP)), d = std::abs(scores[n] - want);
                    square += want*want; off += d*d; largest = d <= largest ? largest : d;
                    if (right[n] > right[size_t(r)*TOKENS + best]) best = i;
                    if (scores[n] > scores[size_t(r)*TOKENS + got]) got = i;
                }
                const double error = std::sqrt(off/square);
                worst = error <= worst ? worst : error;
                other += best != got;
            }
            bool over = false;
            for (size_t i = size_t(rows)*TOKENS; i < size_t(ROWS)*TOKENS; ++i) over |= scores[i] != 12345;
            const bool ok = worst <= way.error && !over && !other;
            bad |= !ok;
            printf("%2d rows  %-7s error %.1e of a row's length, largest %.1e, other best token in %d rows%s%s\n", rows, raw ? "raw" : "limited", worst, largest, other, over ? ", wrote beyond the last row" : "", ok ? "" : "  WRONG");
        }
        p.raw = false;
        std::vector<double> time[3];
        for (int i = 0; i < 9; ++i) {
            const double a = run(rows, mine);
            const double b = then ? run(rows, [&](Encoder & e) { e.step("then", rows > 8 ? "then_product_16" : "then_product_8", {compact, p.input16, out, p.factor, p.sums}, groups, threads, sizes); }) : 0;
            const double c = reading ? run(rows, [&](Encoder & e) { e.step("read", "only_read", {t.data, out}, groups, threads, sizes); }) : 0;
            if (i) { time[0].push_back(a); time[1].push_back(b); time[2].push_back(c); }
        }
        for (auto & v : time) std::sort(v.begin(), v.end());
        printf("%2d rows  %.0f us (%.0f to %.0f)   order before, without limit %.0f   only reading %.0f\n", rows, time[0][4], time[0][0], time[0][7], time[1][4], time[2][4]);
        fflush(stdout);
    }
    puts(bad ? "FAILED" : "all right");
    return bad;
} }
