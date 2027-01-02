// t_rest CORE_FOLDER MODEL.gguf TOKENS [LENGTH]: what does it cost that the chip has rested before a question? A short prompt (50 tokens) after different rests, and with the chip woken up in front of it: that
// is work without any use, in slices of about a millisecond, for 3, 8 or 15 ms. Everybody asks after a rest, and while the text becomes tokens there is time for it.
//   whole   from the prompt's start until its scores are there. The chip's own time of it behind that: if it grows too, the chip runs slower, otherwise it begins later
//   asked   the same, but from the beginning of the waking
// The text is the same each time. Another one makes no difference (chats, through the server). LONGEST=S: leaves out the rests above S seconds.
#include "../../../metalport/gguf/core/model.h"
#include <algorithm>
#include <chrono>
#include <fstream>
#include <iterator>
#include <unistd.h>

using namespace core;
static double now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static double middle(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size()/2]; }

int main(int argc, char ** argv) { @autoreleasepool {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    need(argc >= 4, "usage: t_rest CORE_FOLDER MODEL.gguf TOKENS [LENGTH]");
    const int length = argc > 4 ? atoi(argv[4]) : 50;
    std::ifstream f(argv[3]);
    const std::vector<int32_t> text((std::istream_iterator<int32_t>(f)), std::istream_iterator<int32_t>());
    Engine engine({argv[1]});
    auto model = open_model(engine, argv[2], 2048, false);
    need(int(text.size()) >= length, "the text is too short");
    NSError * error = nil;
    id<MTLLibrary> lib = [engine.chip.device newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal;\nkernel void busy(device float4 * out [[buffer(0)]], constant int & n [[buffer(1)]], uint i [[thread_position_in_grid]])"
        "{ float4 a = float4(i, 1, 2, 3)*1e-3f, b = a.yzwx; for (int k = 0; k < n; ++k) { a = fma(a, b, 0.5f); b = fma(b, a, -0.5f); a = clamp(a, -1.0f, 1.0f); b = clamp(b, -1.0f, 1.0f); } if (a.x == 7) out[0] = a + b; }" options:nil error:&error];
    need(lib, "the kernel for waking doesn't compile");
    id<MTLComputePipelineState> busy = [engine.chip.device newComputePipelineStateWithFunction:[lib newFunctionWithName:@"busy"] error:&error];
    id<MTLBuffer> out = engine.room(64);
    id<MTLCommandQueue> queue = [engine.chip.device newCommandQueue];
    int rounds = 64;
    const auto slice = [&] {
        id<MTLCommandBuffer> b = [queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [b computeCommandEncoder];
        [e setComputePipelineState:busy]; [e setBuffer:out offset:0 atIndex:0]; [e setBytes:&rounds length:4 atIndex:1];
        [e dispatchThreads:MTLSizeMake(1 << 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
        [e endEncoding]; [b commit];
        return b;
    };
    for (int i = 0; i < 12; ++i) { id<MTLCommandBuffer> b = nil; for (int k = 0; k < 8; ++k) b = slice(); [b waitUntilCompleted]; const double ms = (b.GPUEndTime - b.GPUStartTime)*1e3; rounds = std::clamp(int(rounds/ms), 16, 1 << 20); }
    const auto wake = [&](double ms) {
        const double from = now();
        id<MTLCommandBuffer> before = nil;
        while (now() - from < ms) { id<MTLCommandBuffer> b = slice(); if (before) [before waitUntilCompleted]; before = b; }       // never more than two under way, so the prompt hardly waits
    };
    struct Time { double whole, chip, asked; };
    const auto chat = model->chat();                    // always the same one: new memory costs time of its own
    const auto read = [&](int at, double rest, double woken) { @autoreleasepool {
        chat->forget();
        usleep(useconds_t(rest*1e6));
        const double asked = now();
        if (woken > 0) wake(woken);
        const double from = now();
        model->read(*chat, text.data() + at, length);
        const double end = now();
        return Time{end - from, model->times.chip, end - asked};
    } };
    for (int i = 0; i < 6; ++i) read(0, 0, 0);
    printf("%d tokens, a slice of waking is %d rounds\n", length, rounds);
    const double longest = getenv("LONGEST") ? atof(getenv("LONGEST")) : 30;
    for (const auto & [rest, turns] : std::vector<std::pair<double, int>>{{0, 5}, {0.5, 5}, {5, 3}, {30, 1}}) for (const double woken : {0., 3., 8., 15.}) {
        if (rest > longest || (rest > 5 && woken > 0 && woken != 8)) continue;
        std::vector<double> whole, chip, asked;
        for (int i = 0; i < turns; ++i) { const Time t = read(0, rest, woken); whole.push_back(t.whole); chip.push_back(t.chip); asked.push_back(t.asked); }
        printf("rest %4.1f s, ", rest);
        if (woken > 0) printf("woken for %2.0f ms", woken); else printf("not woken      ");
        printf(": whole %6.1f ms, chip %6.1f, asked %6.1f (%d times)\n", middle(whole), middle(chip), middle(asked), turns);
    }
    return 0;
} }
