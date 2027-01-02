// t_handover CORE_FOLDER OWN_FOLDER MODELS [ROUNDS]: what does it cost to hand one product of every layer to the Neural Engine while the GPU works on another piece of the prompt?
// The product is the input of Qwen4's delta net, 2,048 to 12,288, for 30 layers with different made-up Q5_K weights; no model file. OWN_FOLDER has t_handover.metal, MODELS the Core ML
// models `hand512.mlmodelc` and `hand1024.mlmodelc` (lines: two for each token, as the inputs have 15 bits).
// One layer on the GPU: take the last result, open the next weights and inputs (one submission), then the other piece's work (one more). Meanwhile the Neural Engine calculates.
// Ways, in turns:   gpu    all products on the GPU, in the same submissions without any lane
//                   empty  the lane's job does nothing: what the handover costs alone
//                   ne     the real one
// The other piece's work: nothing, the same product with other weights 1 or 4 times, or reading 1 GB (`memory`).
// Ends with 1 if a result of the Neural Engine is further than 2% from the GPU's own.
#include "../../../metalport/gguf/core/engine.h"
#include "../../../metalport/gguf/core/lanes.h"
#include "../../../metalport/gguf/core/units.h"
#include "../../../metalport/gguf/core/qwen4/piece.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <random>

using namespace core;
constexpr int K = 2048, M = 12288, LAYERS = 30, MOST = 512;
constexpr size_t Q5_BYTES = 176, LAYER = size_t(M)*K/256*Q5_BYTES;
template<class T> static T * of(const Span & s) { return (T *) ((char *) s.buffer.contents + s.at); }
struct Hand { int32_t inputs = K, outputs = M; } const hand;

struct Row { std::vector<double> total, prepare, there, back, product, other, around; };
static double at(std::vector<double> v, double share) { if (v.empty()) return 0; std::sort(v.begin(), v.end()); return v[std::min(v.size() - 1, size_t(share*double(v.size())))]; }
static std::string three(const std::vector<double> & v) { char t[96]; snprintf(t, sizeof(t), "%6.3f %6.3f %6.3f", at(v, 0.5)*1e3, at(v, 0.95)*1e3, at(v, 1)*1e3); return t; }

int main(int argc, char ** argv) { @autoreleasepool {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    if (argc < 4) fail("usage: t_handover CORE_FOLDER OWN_FOLDER MODELS [ROUNDS]");
    const int rounds = argc > 4 ? atoi(argv[4]) : 5;
    Engine engine({argv[1], argv[2]});
    need(!engine.chip.unit, "this test is for chips without a matrix unit in the GPU");
    id<MTLDevice> device = engine.chip.device;
    const auto pipeline = [&](std::string_view f) { return engine.pipeline(f, 0); };

    // Weights that look like real ones: 5-bit codes at random, scales of 32 to 63, and minimums that put the middle at about 0
    const Span weights{engine.room(LAYER*LAYERS)}, scales{engine.room(size_t(M)*LAYERS*4)}, x{engine.room(size_t(MOST)*K*2)}, steps{engine.room(MOST*4)},
        out{engine.room(size_t(MOST)*M*4)}, control{engine.room(size_t(MOST)*M*4)}, rest{engine.room(size_t(MOST)*M*4)};
    dispatch_apply(LAYERS, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t l) {
        std::mt19937_64 random(l + 1);
        auto * z = of<uint8_t>(weights) + l*LAYER;
        for (size_t i = 0; i < LAYER/8; ++i) ((uint64_t *) z)[i] = random();
        for (size_t b = 0; b < LAYER/Q5_BYTES; ++b, z += Q5_BYTES) {
            uint32_t s[3] = {};
            for (int i = 0; i < 8; ++i) {       // as in q5.metalh: scales in the first word, minimums in the second, the upper two bits of 4 to 7 in both
                const uint32_t v = 32 + uint32_t(random()%32);
                if (i < 4) { s[0] |= v << 8*i; s[1] |= v << 8*i; }
                else { const int j = 8*(i - 4); s[0] |= (v >> 4) << (j + 6); s[1] |= (v >> 4) << (j + 6); s[2] |= (v & 15) << j | (v & 15) << (j + 4); }
            }
            memcpy(z + 4, s, 12);
            const float d = 1e-4f*(1 + float(random()%100)/100);
            ((__fp16 *) z)[0] = __fp16(d); ((__fp16 *) z)[1] = __fp16(d*15.5f);
        }
    });
    { std::mt19937 random(7); std::normal_distribution<float> normal; for (size_t i = 0; i < size_t(MOST)*K; ++i) of<__fp16>(x)[i] = __fp16(normal(random)*(i%97 ? 1 : 6)); }
    { Passes p(engine.queue, engine.fence, pipeline, 8); p.step("scales", "hand_scales", {weights, scales}, groups(int64_t(M)*LAYERS/8), MTLSizeMake(256, 1, 1), hand); p.finish(); }

    bool good = true;
    const Shared bytes = Shared::make(device, M, K, true);
    need(bool(bytes), "no shared memory for the weights");
    for (const int rows : {512, 256}) {
        Neural neural;
        if (!neural.load(std::string(argv[3]) + "/hand" + std::to_string(2*rows) + ".mlmodelc")) fail("the model for %d lines is missing or doesn't run on the Neural Engine", 2*rows);
        if (neural.K != K || neural.M != M || neural.N != 2*rows || neural.whole != M) fail("the model for %d lines has another size", 2*rows);
        const Shared codes = Shared::make(device, 2*rows, K, true), sums = Shared::make(device, 2*rows, M, false);
        need(codes && sums, "no shared memory for inputs and results");
        std::atomic<int> failed{0};
        const auto open = [&](Passes & p, int l) {
            p.step("open", "hand_open", {weights + size_t(l)*LAYER, scales + size_t(l)*M*4, bytes.span}, groups(M/8), MTLSizeMake(256, 1, 1), hand);
            p.step("inputs", "hand_inputs", {x, codes.span, steps}, groups(rows), LANES, hand);
        };
        const auto add = [&](Passes & p, int l) { p.step("add", "hand_add", {steps, scales + size_t(l)*M*4, sums.span, out}, groups(M/256, rows), LANES, hand); };
        const auto product = [&](Passes & p, int l, const Span & to) {      // piece_product of qwen4/piece.h, for submissions
            struct { int32_t inputs, from, to, line; } a = {K, K, M, int32_t(row_bytes("Q5_K", K))};
            p.step("product", (qwen4::product_name("Q5_K", false) + "32").c_str(), {weights + size_t(l)*LAYER, x, to}, groups(M/qwen4::outputs_at_once("Q5_K", false), rows/32), MTLSizeMake(256, 1, 1), a);
        };
        const auto work = [&](Passes & p, int l, int kind) {
            if (kind < 0) { p.step("read", "hand_read", {weights, rest}, MTLSizeMake(499, 1, 1), MTLSizeMake(256, 1, 1), hand); p.wait(); p.step("read", "hand_read", {weights, rest}, MTLSizeMake(499, 1, 1), MTLSizeMake(256, 1, 1), hand); p.wait(); }
            else for (int i = 0; i < kind; ++i) { product(p, (l + 7 + i)%LAYERS, rest); p.wait(); }
        };
        // Each part alone. The Neural Engine's product: one after the other without the GPU
        {
            Passes p(engine.queue, engine.fence, pipeline, 8);
            p.trace = true;
            for (int i = 0; i < 3; ++i) for (int l = 0; l < LAYERS; ++l) { open(p, l); product(p, l, control); }
            p.finish();
            printf("\n%d tokens, each step alone, mean of %d: ", rows, 3*LAYERS);
            for (const auto & [name, t] : p.steps) printf("%s %.3f ms  ", name.c_str(), t.first/t.second*1e3);
            std::vector<double> alone;
            Lane lane(device);
            id<MTLSharedEvent> now = [device newSharedEvent];
            for (int i = 0; i < 3*LAYERS; ++i) lane.add(now, 0, "ne", [&] { failed += !neural.run(codes, bytes, sums); });
            lane.finish();
            for (const auto & t : lane.times) alone.push_back(t.to - t.from);
            printf("\nthe Neural Engine's product without the GPU, median, 95%%, slowest: %s ms\n", three(alone).c_str());
        }
        {   // Is the result right?
            Passes p(engine.queue, engine.fence, pipeline, 8);
            Lane lane(device);
            for (const int l : {3, 21}) {
                open(p, l);
                const uint64_t ready = p.give();
                p.take(lane, lane.add(p.count, ready, "ne", [&] { failed += !neural.run(codes, bytes, sums); }), "ne");
                add(p, l); product(p, l, control);
                p.give(); lane.finish();
                p.finish();
                double far = 0, all = 0;
                for (size_t i = 0; i < size_t(rows)*M; ++i) { const double a = of<float>(out)[i], b = of<float>(control)[i]; far += (a - b)*(a - b); all += b*b; }
                const double error = std::sqrt(far/all);
                printf("layer %d: the Neural Engine's result is %.2f%% from the GPU's\n", l, error*100);
                good = good && error < 0.02 && all > 0;
            }
        }
        printf("%-7s%-7s| %-22s| %-23s| %-21s| %-21s| %-21s| %-21s| %s\n", "other", "way", "a layer: median best", "GPU to unit: 50 95 max", "unit back to GPU", "the unit's job", "the GPU's other work", "take, open, inputs", "whole chain's gaps between the GPU's submissions, a layer");
        struct Arm { int kind; const char * way; };
        std::vector<Arm> arms;
        for (const int kind : {0, 1, 4, -1}) for (const char * way : {"gpu", "empty", "ne"}) arms.push_back({kind, way});
        std::vector<Row> found(arms.size());
        for (int round = -1; round < rounds; ++round) for (size_t k = 0; k < arms.size(); ++k) { @autoreleasepool {      // the first round only warms up
            const auto & arm = arms[round%2 ? arms.size() - 1 - k : k];
            auto & r = found[size_t(&arm - arms.data())];
            const bool gpu = !strcmp(arm.way, "gpu"), real = !strcmp(arm.way, "ne");
            Passes p(engine.queue, engine.fence, pipeline, 8);
            Lane lane(device);
            if (gpu) for (int l = 0; l < LAYERS; ++l) { product(p, l, out); p.wait(); work(p, l, arm.kind); p.give(); }
            else {
                uint64_t done = 0;
                for (int l = 0; l <= LAYERS; ++l) {
                    if (l) { p.take(lane, done, "ne"); add(p, l - 1); p.wait(); }
                    if (l == LAYERS) break;
                    open(p, l);
                    const uint64_t ready = p.give();
                    done = lane.add(p.count, ready, arm.way, [&, real] { if (real) failed += !neural.run(codes, bytes, sums); });
                    if (arm.kind) work(p, l, arm.kind);
                }
            }
            p.finish(); lane.finish();
            if (round < 0) continue;
            r.total.push_back((p.times.back().to - p.times.front().from)/LAYERS);
            double busy = 0;
            for (const auto & t : p.times) busy += t.to - t.from;
            r.around.push_back((p.times.back().to - p.times.front().from - busy)/LAYERS);
            if (gpu) continue;
            const size_t each = arm.kind ? 2 : 1;
            need(p.times.size() == size_t(LAYERS)*each + 1 && lane.times.size() == size_t(LAYERS), "there are not as many submissions as expected");
            for (size_t l = 0; l < LAYERS; ++l) {
                const auto & give = p.times[l*each], & before = p.times[l*each + each - 1], & after = p.times[(l + 1)*each], & job = lane.times[l];
                r.prepare.push_back(give.to - give.from);
                r.there.push_back(job.from - give.to);
                r.product.push_back(job.to - job.from);
                if (arm.kind) r.other.push_back(before.to - before.from);
                r.back.push_back(after.from - std::max(job.to, before.to));
            }
        } }
        for (size_t k = 0; k < arms.size(); ++k) {
            const auto & r = found[k];
            char other[16]; snprintf(other, sizeof(other), arms[k].kind < 0 ? "memory" : "%d", arms[k].kind);
            printf("%-7s%-7s| %8.3f %8.3f     | %s   | %s | %s | %s | %s | %.3f\n", other, arms[k].way, at(r.total, 0.5)*1e3, at(r.total, 0)*1e3, three(r.there).c_str(), three(r.back).c_str(), three(r.product).c_str(), three(r.other).c_str(),
                three(r.prepare).c_str(), at(r.around, 0.5)*1e3);
        }
        if (failed) { printf("%d products failed\n", failed.load()); good = false; }
    }
    puts(good ? "\nALL GOOD" : "\nNOT GOOD");
    return good ? 0 : 1;
} }
