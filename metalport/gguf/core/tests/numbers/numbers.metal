// Every calculation of round_numbers.metalh on its own, for tests/numbers.mm
#include "round_numbers.metalh"
// The earlier form, with a division by the loop's counter, and its steps one by one
static uint old_share(uint y, uint last) {
    uint sum = 0x80000000u;
    for (uint k = 10; k > last; --k) sum = 0x80000000u - mulhi(y, sum)/k;
    return sum;
}
struct Ask { uint which, from, step; };
kernel void numbers(device uint * out [[buffer(1)]], constant Ask & a [[buffer(30)]], uint i [[thread_position_in_grid]]) {
    const uint x = a.from + i*a.step, y = x*2654435761u ^ 0x5bd1e995u;
    uint r = 0;
    switch (a.which) {
        case 0: r = round_share(x%(ROUND_FAR + 1)); break;
        case 1: r = uint(round_noise(x)); break;
        case 2: r = round_log2(x | 1); break;
        case 3: r = round_behind(x & (ROUND_GAPS - 1), y >> (x & 15)); break;
        case 4: r = uint(round_fixed(as_type<float>(x))); break;
        case 5: r = uint(round_order(as_type<float>(x))); break;
        case 6: r = mulhi(x, y); break;
        case 7: r = x/(1 + y%10); break;
        case 8: r = uint(ulong(x)*3098164009u >> 55); break;
        case 9: r = uint(ulong(x)*3098164009u >> 23); break;
        case 10: r = round_random(uint4{x, y, 0, 0}, 1, 2)[x & 3]; break;
        case 11: { const ulong whole = (ulong(y) << 7) + x; const uint p = x & 0xffffff; r = uint((whole >> 24)*p + (((whole & 0xffffff)*p + 0xffffff) >> 24)); break; }
        case 12: r = uint(round_luck(x%ROUND_FAR, y%200000, x, 3, 4)); break;
        case 13: r = old_share(x, 0); break;
        case 14: r = old_share(x, 1); break;
        case 15: r = old_share(x, 8); break;
        case 16: r = old_share(x, 9); break;
        case 17: r = mulhi(x, y)/2; break;
        case 18: r = 0x80000000u - mulhi(x, y)/3; break;
    }
    out[i] = r;
}
