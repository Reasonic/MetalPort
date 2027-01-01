// t_muse_small_exact CORE_FOLDER TARGET.gguf: the draft's exact scores for a few words with the model's real output table in the order q4.rows32, against the processor, and their time.
#include "../../../metalport/gguf/core/muse_draft.h"
#include "../../../metalport/gguf/core/engine.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <random>
using namespace core;
using muse::WIDTH, muse::TOKENS;

int main(int argc, char ** argv) { @autoreleasepool {
    if (argc < 3) fail("usage: CORE_FOLDER TARGET");
    Engine engine({argv[1]});
    printf("%s\n", engine.chip.device.name.UTF8String);
    File file(argv[2]);
    const auto & place = file.tensors.at("output.weight");
    std::vector<uint8_t> bytes(place.bytes);
    file.read(place, bytes.data());
    Tensor t; t.type = place.type; t.ne[0] = place.ne[0]; t.ne[1] = place.ne[1]; t.order = "q4.rows32";
    const auto & o = *std::find_if(orders().begin(), orders().end(), [&](const Order & x) { return t.order == x.name; });
    t.data.buffer = engine.room(o.bytes(t));
    o.make(engine.chip, t, bytes.data(), (uint8_t *) t.data.buffer.contents);

    struct Small { int columns, numbers, eight, words, room; } small = {1280, 1152, 128, 256, 512};
    const size_t room = size_t(small.room);
    const Span input{engine.room(ROWS*WIDTH*2)}, factor{engine.room(ROWS*4)}, sums{engine.room(ROWS*26*4)}, list{engine.room(ROWS*room*4)}, exact{engine.room((ROWS*room + 64)*4)}, check{engine.room(sizeof(Check))};
    auto * x = (__fp16 *) input.buffer.contents; auto * f = (float *) factor.buffer.contents, * s = (float *) sums.buffer.contents, * got = (float *) exact.buffer.contents; auto * words = (uint32_t *) list.buffer.contents;
    std::mt19937 random(1);
    std::normal_distribution<float> normal;
    for (int r = 0; r < ROWS; ++r) {
        f[r] = float(1 << r%5);
        for (int i = 0; i < WIDTH; ++i) { x[r*WIDTH + i] = __fp16(normal(random)*(i%97 ? 0.1f : 2.0f)); s[r*26 + i/256] += float(x[r*WIDTH + i]); }
        for (size_t k = 0; k < room; ++k) words[size_t(r)*room + k] = k < 256 + random()%8 ? uint32_t(random()%TOKENS) : ~0u;
        words[size_t(r)*room] = 0; words[size_t(r)*room + 1] = TOKENS - 1;
    }
    bool bad = false;
    for (int rows : {1, 7, 8, 9, 16}) {
        for (size_t i = 0; i < ROWS*room + 64; ++i) got[i] = 12345;
        std::vector<double> time;
        for (int turn = 0; turn < 9; ++turn) {
            ((Check *) check.buffer.contents)->rows = uint32_t(rows);
            id<MTLCommandBuffer> b = [engine.queue commandBuffer];
            Encoder e;
            e.engine = &engine; e.enc = [b computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]; e.check = e.checks = check; e.rows = rows;
            for (int i = 0; i < 4; ++i) { e.step("exact", "small_exact_unit", {t.data, input, factor, sums, list, exact}, MTLSizeMake(room/256, size_t(rows), 1), MTLSizeMake(256, 1, 1), small); e.wait(); }
            [e.enc endEncoding]; [b commit]; [b waitUntilCompleted];
            if (b.error) fail("%s", b.error.localizedDescription.UTF8String);
            time.push_back((b.GPUEndTime - b.GPUStartTime)*1e6/4);
        }
        std::sort(time.begin(), time.end());
        double worst = 0, length = 0;
        bool over = false;
        for (size_t i = 0; i < ROWS*room + 64; ++i) {
            if (i >= size_t(rows)*room) { over |= got[i] != 12345; continue; }
            if (words[i] == ~0u) { over |= got[i] != -INFINITY; continue; }
            double v = 0;
            const size_t r = i/room;
            for (int k = 0; k < WIDTH; ++k) {
                const uint8_t * b = bytes.data() + (size_t(words[i])*26 + size_t(k/256))*144;
                __fp16 d[2]; memcpy(d, b, 4);
                v += (double(d[0])*(b[4] & 63)*(b[16 + k%256/64*32 + k%32] >> (k%64/32*4) & 15) - double(d[1])*(b[8] & 63))*double(x[r*WIDTH + size_t(k)])*f[r];
            }
            worst = std::abs(got[i] - v) <= worst ? worst : std::abs(got[i] - v); length = std::max(length, std::abs(v));
        }
        const bool ok = worst <= 1e-3*length && !over;
        bad |= !ok;
        printf("%2d rows  largest error %.1e, largest score %.1f%s%s   %.0f us (%.0f to %.0f)\n", rows, worst, length, over ? ", wrote a wrong place" : "", ok ? "" : "  WRONG", time[4], time[0], time[8]);
    }
    puts(bad ? "FAILED" : "all right");
    return bad;
} }
