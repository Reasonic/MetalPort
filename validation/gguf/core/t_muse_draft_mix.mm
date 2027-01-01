// t_muse_draft_mix CORE DRAFT.gguf: the product with conv_proj in both orders (16 and 8 bits) with the real weights, against the processor, and its time.
// Build: clang++ -O2 -std=c++20 -fobjc-arc -framework Foundation -framework Metal -framework IOKit t_muse_draft_mix.mm CORE/{engine,file}.mm CORE/muse_draft/{tiles,mix8}.mm
#include "../../../metalport/gguf/core/muse_draft.h"
#include "../../../metalport/gguf/core/engine.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
using namespace core;
constexpr int WIDTH = muse_draft::WIDTH, OUTPUTS = 4*muse_draft::GROUPS;
static float number(const uint8_t * b) { uint32_t v = 0; memcpy((char *) &v + 2, b, 2); float f; memcpy(&f, &v, 4); return f; }

int main(int argc, char ** argv) { @autoreleasepool {
    if (argc < 3) return 2;
    Engine engine({argv[1], std::string(argv[1]) + "/muse", std::string(argv[1]) + "/muse_draft"});
    File file(argv[2]);
    const Span x{engine.room(size_t(ROWS)*WIDTH*4)}, out{engine.room(size_t(ROWS)*OUTPUTS*4)}, check{engine.room(sizeof(Check))};
    std::mt19937 random(1);
    std::normal_distribution<float> normal;
    float * v = (float *) x.buffer.contents;
    for (size_t i = 0; i < size_t(ROWS)*WIDTH; ++i) v[i] = normal(random);         // like a normed row
    struct Kind { const char * order, * function; double limit; };
    const Kind kinds[] = {{"bf16.tiles16", "dt_mix", 1e-5}, {"bf16.i8.tiles16", "dt_mix8", 1.5e-2}};
    std::vector<Span> weights[2];
    bool bad = false;
    auto run = [&](const Kind & k, int rows, const std::vector<Span> & all) {
        ((Check *) check.buffer.contents)->rows = uint32_t(rows);
        id<MTLCommandBuffer> b = [engine.queue commandBuffer];
        Encoder e; e.engine = &engine; e.enc = [b computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]; e.check = e.checks = check; e.rows = rows;
        for (const auto & w : all) { e.step("mix", k.function, {w, x, out}, OUTPUTS/16, 416); e.wait(); }
        [e.enc endEncoding]; [b commit]; [b waitUntilCompleted];
        if (b.error) fail("%s", b.error.localizedDescription.UTF8String);
        return (b.GPUEndTime - b.GPUStartTime)*1e6/double(all.size());
    };
    double worst[2] = {};
    for (int l = 0; l < muse_draft::LAYERS; ++l) for (const char * part : {"attn", "ffn"}) {
        const auto & place = file.tensors.at("blk." + std::to_string(l) + "." + part + "_conv_proj.weight");
        Tensor t; t.type = place.type; t.ne[0] = place.ne[0]; t.ne[1] = place.ne[1];
        std::vector<uint8_t> bytes(place.bytes);
        file.read(place, bytes.data());
        std::vector<double> right(size_t(ROWS)*OUTPUTS);
        double * R = right.data(); const uint8_t * B = bytes.data();
        dispatch_apply(OUTPUTS, DISPATCH_APPLY_AUTO, ^(size_t m) { for (int r = 0; r < ROWS; ++r) { double s = 0; for (int i = 0; i < WIDTH; ++i) s += double(number(B + (m*WIDTH + size_t(i))*2))*v[r*WIDTH + i]; R[size_t(r)*OUTPUTS + m] = s; } });
        for (int k = 0; k < 2; ++k) {
            const Order & o = *std::find_if(orders().begin(), orders().end(), [&](const Order & x) { return !strcmp(x.name, kinds[k].order); });
            need(o.fits(t, bytes.data()), "the order does not fit");
            weights[k].push_back({engine.room(o.bytes(t))});
            o.make(engine.chip, t, bytes.data(), (uint8_t *) weights[k].back().buffer.contents);
            for (int rows : {1, 5, 8, 11, 16}) {
                float * y = (float *) out.buffer.contents;
                for (size_t i = 0; i < size_t(ROWS)*OUTPUTS; ++i) y[i] = 12345;
                run(kinds[k], rows, {weights[k].back()});
                double square = 0, off = 0;
                for (size_t i = 0; i < size_t(rows)*OUTPUTS; ++i) { square += right[i]*right[i]; off += (y[i] - right[i])*(y[i] - right[i]); }
                const double error = std::sqrt(off/square);
                bool over = false;
                for (size_t i = size_t(rows)*OUTPUTS; i < size_t(ROWS)*OUTPUTS; ++i) over |= y[i] != 12345;
                worst[k] = error <= worst[k] ? worst[k] : error;
                if (!(error <= kinds[k].limit) || over) { bad = true; printf("WRONG: %s, layer %d %s, %d rows: error %.1e%s\n", kinds[k].order, l, part, rows, error, over ? ", wrote beyond the last row" : ""); }
            }
        }
    }
    for (int rows : {1, 8, 16}) {
        std::vector<double> time[2];
        for (int i = 0; i < 15; ++i) for (int k = 0; k < 2; ++k) { const double t = run(kinds[k], rows, weights[k]); if (i) time[k].push_back(t); }
        for (auto & t : time) std::sort(t.begin(), t.end());
        printf("%2d rows: 16 bits %.1f us a product (%.1f to %.1f), 8 bits %.1f (%.1f to %.1f)\n", rows, time[0][7], time[0][0], time[0][13], time[1][7], time[1][0], time[1][13]);
    }
    printf("largest error of a product relative to its length: 16 bits %.1e, 8 bits %.1e\n%s\n", worst[0], worst[1], bad ? "FAILED" : "all right");
    return bad;
} }
