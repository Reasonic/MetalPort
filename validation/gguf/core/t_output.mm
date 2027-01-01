// t_output CORE_FOLDER OWN_FOLDER MODEL.gguf TOKENS MODEL.mlmodelc READ_MODEL.mlmodelc: would the output products of Qwen4's delta net (ssm_out) and attention (attn_output), 4,096 to 2,048, be worth it on the Neural Engine?
// OWN_FOLDER has t_output.metal. MODEL.mlmodelc: 4096x4096 for 2,048 lines. READ_MODEL: 2048x12288 for 2,048 lines, today's. CORE_MODELS: the folder of today's models, for the third part. M4 Max.
// 1. Error: real inputs of every layer, tokens 1,951 to 2,925 of a text, against the whole product in FP64. Weights as one line of INT8 with one step for each output (today's form), and as two lines, a high and a low part.
//    Beside it today's q, with one line (what we accept) and with two, and the GPU's own output product in FP16.
// 2. Time: the product on the GPU, what the GPU needs to hand it over (weights, inputs, sums), and the product on the Neural Engine. All layers in turn, so no weight is still in a cache.
// 3. Does the GPU get slower if the Neural Engine has more to do? A prompt of 3,900 tokens as it's read today, alone and with more products beside it, which belong to nobody: about 160 in all, and as many as it can.
// THE RULE, written down before the first run: worth building if the error with two lines is at most that of today's q, in the middle and in the worst layer, for both products, and if 3,900 tokens save at least 120 ms:
//   120*(GPU delta - handing over) + 40*(GPU attention - handing over) - what the GPU loses with about 160 products more - 160*0.01 for the stops. Ends with 1 if something is broken, not if it isn't worth it.
#define ACCELERATE_NEW_LAPACK 1
#include <Accelerate/Accelerate.h>
#include "../../../metalport/gguf/core/model.h"
#include "../../../metalport/gguf/core/qwen4/neural.h"
#include "../../../metalport/gguf/core/qwen4/piece.h"
#include "../../../metalport/gguf/core/qwen4.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <iterator>
#include <libproc.h>
#include <random>
#include <unistd.h>

using namespace core;
using namespace qwen4;
constexpr int ROWS_READ = 975, IN = 4096, LINES = 2048;
struct Hand { int32_t inputs, outputs, wide, what = 0; };
static double now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static double middle(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size()/2]; }
static double most(const std::vector<double> & v) { return *std::max_element(v.begin(), v.end()); }
static double megabytes() { rusage_info_v4 r{}; proc_pid_rusage(getpid(), RUSAGE_INFO_V4, (rusage_info_t *) &r); return double(r.ri_phys_footprint)/1e6; }
template<class T> static T * of(const Span & s) { return (T *) ((char *) s.buffer.contents + s.at); }

struct Case { int number = 0; const qwen4::Layer * l = nullptr; Span half, full, in; std::vector<float> owed; };      // half or full: the output product's input, FP16 or FP32. in: the block's input, FP16

int main(int argc, char ** argv) { @autoreleasepool {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    need(argc == 7, "usage: t_output CORE_FOLDER OWN_FOLDER MODEL.gguf TOKENS MODEL.mlmodelc READ_MODEL.mlmodelc");
    std::ifstream f(argv[4]);
    const std::vector<int32_t> text((std::istream_iterator<int32_t>(f)), std::istream_iterator<int32_t>());
    need(text.size() > 3900, "the text is too short");
    setenv("CORE_LONG", "17", 1); setenv("CORE_PIECE", "1024", 1);
    Engine engine({argv[1], argv[2]});
    need(engine.chip.matrices && !engine.chip.unit, "this test is for the M4 Max's way");
    id<MTLDevice> device = engine.chip.device;

    // Both ways note where their values lie. They are read when the part is through, before the next one takes the scratch memory
    std::vector<Case> delta, attention;
    bool on = false;
    struct { const qwen4::Layer * l = nullptr; qwen4::Places p; } last;
    int wrapped = 0;
    for (auto & w : ways()) if (std::string(w.name) == "qwen4.delta.blocks" || std::string(w.name) == "qwen4.attention.joined2") {
        ++wrapped;
        w.encode = [&, todays = w.encode](Encoder & e, const core::Layer & l, const core::Places & p, int rows) { if (on) { last.l = &static_cast<const qwen4::Layer &>(l); last.p = static_cast<const qwen4::Places &>(p); } todays(e, l, p, rows); };
    }
    need(wrapped == 2, "a way has another name now");
    auto model = open_model(engine, argv[3], 4096, false);
    need(model->most >= 1024, "this model takes no pieces of 1,024 tokens");
    auto * neural = neural_of(*model);
    need(neural, "no Neural Engine here"); neural->settle(); need(neural->works(), "today's models are missing");
    const auto shared = [&](size_t bytes) { return Span{[device newBufferWithLength:bytes options:MTLResourceStorageModeShared]}; };
    {
        model->together = Model::NEVER;
        model->watch = [&](const char * name, int layer, const float * values, int) {
            const bool a = !strcmp(name, "attn_output");
            if (!on || !last.l || (!a && strcmp(name, "linear_attn_out"))) return;
            Case c; c.number = layer; c.l = last.l;
            // the places as the ways take them from the scratch memory. If that changes, the GPU's error below is no longer small
            Pieces piece{last.p.scratch};
            const int room = (ROWS_READ + 15)/16*16, full = (ROWS_READ + 7)/8*8;
            if (a) { piece(full*QUERIES*2*WIDE); piece(full*SHARED*WIDE); piece(full*SHARED*WIDE); piece(full*HEAD); const Span out = piece(full*IN); c.full = shared(size_t(full)*IN*4); memcpy(of<char>(c.full), of<char>(out), size_t(ROWS_READ)*IN*4); }
            else {
                piece(int64_t(room)*(CHANNELS + VALUES*HEAD)); piece(room*2*VALUES); piece(ROWS_READ*2*VALUES); piece(room*KEYS*HEAD); piece(room*KEYS*HEAD); piece(room*VALUES*HEAD); piece(room*VALUES*HEAD); piece((ROWS/8 + (ROWS_READ + 7)/8)*VALUES*144);
                const Span gated = piece(room*VALUES*HEAD/2); c.half = shared(size_t(room)*IN*2); memcpy(of<char>(c.half), of<char>(gated), size_t(ROWS_READ)*IN*2);
            }
            c.in = shared(size_t(room)*WIDTH*2); memcpy(of<char>(c.in), of<char>(last.p.input16), size_t(ROWS_READ)*WIDTH*2);
            c.owed.assign(values, values + size_t(ROWS_READ)*WIDTH);
            (a ? attention : delta).push_back(std::move(c));
            last.l = nullptr;
        };
        auto chat = model->chat();
        for (int i = 0; i < 3; ++i) { on = i == 2; model->read(*chat, text.data() + i*ROWS_READ, ROWS_READ); }
        on = false; model->watch = nullptr;
    }
    printf("%s, %zu delta nets, %zu attentions, %d tokens behind %d\n", device.name.UTF8String, delta.size(), attention.size(), ROWS_READ, 2*ROWS_READ);
    need(delta.size() == 30 && attention.size() == 10, "not all layers were seen");

    const double before = megabytes();
    core::Neural wide, today;
    need(wide.load(argv[5]) && wide.K == IN && wide.M == IN && wide.whole == IN && wide.N == LINES, "the model for the output products");
    need(today.load(argv[6]) && today.K == WIDTH && today.M == 12288 && today.N == LINES, "today's model");
    const auto x = Shared::make(device, LINES, IN, true), w = Shared::make(device, IN, IN, true), y = Shared::make(device, LINES, IN, false);
    const auto xq = Shared::make(device, LINES, WIDTH, true), wq = Shared::make(device, 12288, WIDTH, true), yq = Shared::make(device, LINES, 12288, false), yl = Shared::make(device, LINES, 12288, false);
    need(x && w && y && xq && wq && yq && yl, "no shared memory");
    const Span steps = shared(1024*4), scales = shared(12288*4), out = shared(size_t(1024)*8192*4), check = shared(1024);
    memset(x.base, 0, size_t(LINES)*IN); memset(xq.base, 0, size_t(LINES)*WIDTH);

    const auto gpu = [&](auto f) {
        id<MTLCommandBuffer> b = [engine.queue commandBuffer];
        Encoder e; e.engine = &engine; e.check = check; e.rows = 1; e.enc = [b computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        f(e);
        [e.enc endEncoding]; [b commit]; [b waitUntilCompleted];
        need(!b.error, "the GPU failed");
        return (b.GPUEndTime - b.GPUStartTime)*1e3;
    };
    const MTLSize EIGHT = MTLSizeMake(256, 1, 1);
    const auto inputs = [&](Encoder & e, const Case & c, bool q) {
        const Hand h{q ? WIDTH : IN, 0, 0};
        if (!q && c.full.buffer) e.step("inputs", "output_inputs", {c.full, x.span, steps}, groups(ROWS_READ), LANES, h);
        else e.step("inputs", "neural_inputs", {q ? c.in : c.half, q ? xq.span : x.span, steps}, groups(ROWS_READ), LANES, h);
    };
    const auto weight = [](const Case & c, bool q) -> const Tensor & { const Tensor & t = (*c.l)[q ? "attn_q" : c.l->attention ? "attn_output" : "ssm_out"]; need(t.type == "Q8_0" && t.order == "file", "the weight's form"); return t; };
    // the product with weights of one line or two. The result lies in `out`
    const auto product = [&](const Case & c, bool q, bool two) {
        const Tensor & t = weight(c, q);
        Hand h{q ? WIDTH : IN, q ? 12288 : IN, int32_t(t.ne[1])};
        need(t.ne[0] == h.inputs && h.wide == (q ? 8192 : WIDTH), "the weight's size");
        gpu([&](Encoder & e) { e.step("scales", "neural_scales_q8", {t.data, scales}, groups(h.wide/8), EIGHT, h); });
        const auto & W = q ? wq : w; const auto & Y = q ? yq : y;
        const auto run = [&](const Shared & to) { need((q ? today : wide).run(q ? xq : x, W, to), "the Neural Engine failed"); };
        if (!two) {
            gpu([&](Encoder & e) { e.step("open", "neural_open_q8", {t.data, scales, W.span}, groups(h.wide/8), EIGHT, h); inputs(e, c, q); });
            run(Y);
            gpu([&](Encoder & e) { e.step("add", "neural_add", {steps, scales, Y.span, out}, groups(h.wide/256, ROWS_READ), LANES, h); });
        } else if (q) {                 // today's model has no room for both parts, so they go one after the other. For the error only
            for (const int what : {1, 2}) { h.what = what; gpu([&](Encoder & e) { e.step("open", "output_open", {t.data, scales, W.span}, groups(h.wide/8), EIGHT, h); inputs(e, c, q); }); run(what == 1 ? yq : yl); }
            gpu([&](Encoder & e) { e.step("add", "output_add", {steps, scales, yq.span, yl.span, out}, groups(h.wide/256, ROWS_READ), LANES, h); });
        } else {
            gpu([&](Encoder & e) { e.step("open", "output_open", {t.data, scales, W.span}, groups(h.wide/8), EIGHT, h); inputs(e, c, q); });
            run(Y);
            gpu([&](Encoder & e) { e.step("add", "output_add", {steps, scales, Y.span, Y.span + size_t(h.wide)*2, out}, groups(h.wide/256, ROWS_READ), LANES, h); });
        }
    };
    const auto exact = [&](const Case & c, bool q) {
        const Tensor & t = weight(c, q);
        const size_t K = size_t(t.ne[0]), M = size_t(t.ne[1]), N = size_t(ROWS_READ);
        std::vector<double> a(N*K), b(M*K), r(N*M);
        if (!q && c.full.buffer) for (size_t i = 0; i < N*K; ++i) a[i] = double(of<float>(c.full)[i]);
        else for (size_t i = 0; i < N*K; ++i) a[i] = double(of<__fp16>(q ? c.in : c.half)[i]);
        const uint8_t * z = of<uint8_t>(t.data); double * to = b.data();
        dispatch_apply(M, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t m) {
            for (size_t k = 0; k < K/32; ++k) { const uint8_t * s = z + (m*K/32 + k)*34; __fp16 d; memcpy(&d, s, 2); for (size_t i = 0; i < 32; ++i) to[m*K + k*32 + i] = double(d)*double(int8_t(s[2 + i])); }
        });
        cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, int(N), int(M), int(K), 1, a.data(), int(K), b.data(), int(K), 0, r.data(), int(M));
        return r;
    };
    const auto error = [](const float * is, const std::vector<double> & should) { double off = 0, all = 0; for (size_t i = 0; i < should.size(); ++i) { const double d = double(is[i]) - should[i]; off += d*d; all += should[i]*should[i]; } return std::sqrt(off/all); };

    // 1
    std::map<std::string, std::vector<double>> far;
    const auto note = [&](const std::string & name, const float * is, const std::vector<double> & should) { const double v = error(is, should); need(std::isfinite(v), "not a number"); far[name].push_back(v); };
    for (const auto * list : {&delta, &attention}) for (const auto & c : *list) {
        const std::string name = c.l->attention ? "attention's output" : "delta net's output";
        const auto should = exact(c, false);
        note(name + ", GPU in FP16, as today", c.owed.data(), should);
        for (const bool two : {false, true}) { product(c, false, two); note(name + (two ? ", two lines" : ", one line"), of<float>(out), should); }
        if (c.l->attention) { const auto q = exact(c, true); for (const bool two : {false, true}) { product(c, true, two); note(two ? "attention's q, two lines" : "attention's q, one line, as today", of<float>(out), q); } }
    }
    for (const auto & [name, v] : far) printf("error: %-45s middle %.3f%%, worst layer %.3f%%  (%zu layers)\n", name.c_str(), 100*middle(v), 100*most(v), v.size());
    bool good = most(far["delta net's output, GPU in FP16, as today"]) < 1e-2 && most(far["attention's output, GPU in FP16, as today"]) < 1e-2;
    if (!good) puts("BROKEN: the GPU's own result is far from the whole product, so the inputs were not taken from the right places");
    const auto & q = far["attention's q, one line, as today"];
    bool fine = true;
    for (const char * name : {"delta net's output, two lines", "attention's output, two lines"}) fine = fine && middle(far[name]) <= middle(q) && most(far[name]) <= most(q);
    printf("the rule's first half, two lines at most as far as today's q: %s\n", fine ? "KEPT" : "BROKEN");

    // 2
    const auto alone = [&](Encoder & e, const Case & c) {
        if (!c.full.buffer) return piece_product(e, "product", weight(c, false), c.half, IN, out, WIDTH, ROWS_READ, false);
        in_tiles(ROWS_READ, 8, [&](int n, int first, int tiles) { e.step("product", ("attention_piece_output_" + std::to_string(n)).c_str(), {weight(c, false).data, c.full + size_t(first)*IN*4, out + size_t(first)*WIDTH*4}, groups(WIDTH/16, tiles), EIGHT); });
    };
    std::map<std::string, std::vector<double>> ms;
    for (int turn = -1; turn < 7; ++turn) for (const auto * list : {&delta, &attention}) {
        const std::string name = list == &delta ? "delta" : "attention";
        const Hand h{IN, IN, WIDTH};
        const double n = double(list->size());
        const double a = gpu([&](Encoder & e) { for (const auto & c : *list) { alone(e, c); e.wait(); } })/n;
        const double b = gpu([&](Encoder & e) { for (const auto & c : *list) {
            e.step("open", "output_open", {weight(c, false).data, scales, w.span}, groups(WIDTH/8), EIGHT, h); inputs(e, c, false); e.wait();
            e.step("add", "output_add", {steps, scales, y.span, y.span + size_t(WIDTH)*2, out}, groups(WIDTH/256, ROWS_READ), LANES, h); e.wait();
        } })/n;
        const double o = gpu([&](Encoder & e) { for (const auto & c : *list) { e.step("open", "output_open", {weight(c, false).data, scales, w.span}, groups(WIDTH/8), EIGHT, h); e.wait(); } })/n;
        if (turn >= 0) { ms[name + " GPU"].push_back(a); ms[name + " hand"].push_back(b); ms[name + " open"].push_back(o); }
    }
    for (int i = -3; i < 30; ++i) { const double a = now(); need(wide.run(x, w, y), "the Neural Engine failed"); const double b = now(); need(today.run(xq, wq, yq), "the Neural Engine failed"); if (i >= 0) { ms["unit"].push_back(b - a); ms["today"].push_back(now() - b); } }
    for (const char * name : {"delta", "attention"}) { const std::string n = name; printf("time: %s's output: GPU %.3f ms a product. Handing it over %.3f ms of the GPU, of it the weights alone %.3f\n", name, middle(ms[n + " GPU"]), middle(ms[n + " hand"]), middle(ms[n + " open"])); }
    printf("time: on the Neural Engine %.3f ms (%.3f at most), today's product %.3f\n", middle(ms["unit"]), most(ms["unit"]), middle(ms["today"]));
    printf("memory: this process %.0f MB more with the model and two sizes of shared memory, %.0f MB of it would be shared memory for two pieces (calculated)\n", megabytes() - before, 2*(double(LINES)*IN + double(IN)*IN + double(LINES)*IN*2)/1e6);

    // 3
    delta.clear(); attention.clear();
    std::vector<double> busy[3], total[3], count[3];
    std::vector<Segment> all;
    const std::vector<int> cuts{992, 960, 992, 956};
    const auto read = [&] { @autoreleasepool {
        auto chat = model->chat();
        model->together = 1; all.clear();
        trial = {false, false, false, 1024, cuts, &all};
        const double from = now(); model->read(*chat, text.data(), 3900); return now() - from;
    } };
    read();
    for (int turn = 0; turn < 5; ++turn) for (int k = 0; k < 3; ++k) {
        const int how = turn%2 ? 2 - k : k;
        std::atomic<bool> stop{false}; std::atomic<int> jobs{0}; std::atomic<bool> failed{false};
        std::thread other;
        if (how) other = std::thread([&] { while (!stop) @autoreleasepool { const double from = now(); if (!wide.run(x, w, y)) failed = true; ++jobs; if (how == 1) { const double left = 12 - (now() - from); if (left > 0) usleep(useconds_t(left*1e3)); } } });
        const double t = read();
        stop = true; if (other.joinable()) other.join();
        need(!failed && !neural->replaced, "the Neural Engine failed");
        double works = 0;
        for (const auto & s : all) works += s.to - (s.waits ? std::max(s.from, s.job_to) : s.from);
        busy[how].push_back(works*1e3); total[how].push_back(t); count[how].push_back(jobs);
    }
    trial = {};
    for (int how = 0; how < 3; ++how) printf("beside: 3900 tokens, %-28s the GPU works %.1f ms (%.1f to %.1f), %.1f ms in all, %.0f other products\n", how == 0 ? "as today:" : how == 1 ? "with about 160 more products:" : "with as many as it can:", middle(busy[how]),
        *std::min_element(busy[how].begin(), busy[how].end()), most(busy[how]), middle(total[how]), middle(count[how]));
    const double slower = middle(busy[1]) - middle(busy[0]), d = 120*(middle(ms["delta GPU"]) - middle(ms["delta hand"])), a = 40*(middle(ms["attention GPU"]) - middle(ms["attention hand"])), saves = d + a - slower - 1.6;
    printf("the rule's second half: delta %.0f ms, attention %.0f, the GPU gets slower by %.0f, stops 2: %.0f ms less at 3,900 tokens, at least 120: %s\n", d, a, slower, saves, saves >= 120 ? "KEPT" : "BROKEN");
    puts(good ? "ALL DONE" : "BROKEN");
    return good ? 0 : 1;
} }
