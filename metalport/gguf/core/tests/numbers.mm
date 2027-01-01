// Does this chip calculate round_numbers.metalh exactly like the processor? Millions of numbers for each calculation.
// In metalport/gguf/core: clang++ -std=c++20 -fobjc-arc -O2 -I. tests/numbers.mm engine.mm -framework Metal -framework Foundation -framework IOKit -o numbers
// numbers CORE NUMBERS        the folder with round_numbers.metalh, and tests/numbers
#include "engine.h"
#include "round_numbers.metalh"
#include <cstdio>
using namespace core;
// The earlier form of the share, and its steps one by one: wrong on an M4 Max. Steps like c - mulhi(a, b)/3 are the reason, the last case shows one alone
static uint old_share(uint y, uint last) {
    uint sum = 0x80000000u;
    for (uint k = 10; k > last; --k) sum = 0x80000000u - mulhi(y, sum)/k;
    return sum;
}
static uint want(uint which, uint x) {
    const uint y = x*2654435761u ^ 0x5bd1e995u;
    switch (which) {
        case 0: return round_share(x%(ROUND_FAR + 1));
        case 1: return uint(round_noise(x));
        case 2: return round_log2(x | 1);
        case 3: return round_behind(x & (ROUND_GAPS - 1), y >> (x & 15));
        case 4: return uint(round_fixed(as_type<float>(x)));
        case 5: return uint(round_order(as_type<float>(x)));
        case 6: return mulhi(x, y);
        case 7: return x/(1 + y%10);
        case 8: return uint(ulong(x)*3098164009u >> 55);
        case 9: return uint(ulong(x)*3098164009u >> 23);
        case 10: return round_random(uint4{x, y, 0, 0}, 1, 2)[x & 3];
        case 11: { const ulong whole = (ulong(y) << 7) + x; const uint p = x & 0xffffff; return uint((whole >> 24)*p + (((whole & 0xffffff)*p + 0xffffff) >> 24)); }
        case 12: return uint(round_luck(x%ROUND_FAR, y%200000, x, 3, 4));
        case 13: return old_share(x, 0);
        case 14: return old_share(x, 1);
        case 15: return old_share(x, 8);
        case 16: return old_share(x, 9);
        case 17: return mulhi(x, y)/2;
        case 18: return 0x80000000u - mulhi(x, y)/3;
    }
    return 0;
}
int main(int argc, char ** argv) {
    need(argc == 3, "numbers CORE NUMBERS");
    const char * names[] = {"share", "noise", "log2", "behind", "fixed", "order", "high half of a product", "division", "product >> 55", "product >> 23", "random", "part of a sum", "luck", "old share", "old share, 9 steps", "old share, 2 steps", "old share, 1 step", "product/2", "1 - product/3"};
    Engine e({argv[1], argv[2]});
    constexpr uint N = 1 << 22;
    Span out{e.room(size_t(N)*4), 0};
    printf("%s, %u numbers each\n", e.chip.device.name.UTF8String, N);
    int bad = 0;
    for (uint which = 0; which < std::size(names); ++which) @autoreleasepool {
        struct { uint which, from, step; } ask{which, 77, 1021};
        id<MTLCommandBuffer> cb = [e.queue commandBuffer];
        Encoder en;
        en.engine = &e;
        en.enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        en.checks = out; en.counts[0] = 1;
        en.chat(-1);
        en.step("numbers", "numbers", {out}, MTLSizeMake(N/256, 1, 1), MTLSizeMake(256, 1, 1), ask);
        [en.enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
        need(!cb.error, "the chip reports an error");
        int wrong = 0;
        for (uint i = 0; i < N; ++i) {
            const uint x = ask.from + i*ask.step, got = ((const uint *) out.buffer.contents)[i], right = want(which, x);
            if (got != right && wrong++ < 4) printf("  %s of %u: %u instead of %u (%d)\n", names[which], x, got, right, int(got - right));
        }
        printf("%-24s %d wrong\n", names[which], wrong);
        bad += wrong && which < 13;         // from 13 on only to know: nothing uses them
    }
    puts(bad ? "NOT good" : "good");
    return bad != 0;
}
