// The order q4.tiles16 on the processor, with made-up weights: nothing is lost, every code and pair lies where q4_tiles16.metalh says, every minimum
// comes back, and files with other scales are refused. No GPU.
// clang++ -std=c++20 -O2 -fobjc-arc -framework Foundation -framework Metal validation/gguf/core/t_core_tiles16.mm metalport/gguf/core/q4_tiles16.mm -o t_core_tiles16
#include "../../../metalport/gguf/core/core.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
namespace core { std::vector<Order> & orders() { static std::vector<Order> list; return list; } }
using namespace core;

static int wrong = 0;
static void check(bool ok, const char * what) { if (!ok) { ++wrong; printf("WRONG: %s\n", what); } }
static uint64_t seed = 88172645463325252ull;
static uint64_t next() { seed ^= seed << 13; seed ^= seed >> 7; seed ^= seed << 17; return seed; }
static void head(uint8_t * b, uint16_t scale, uint16_t minimum, int factor) {
    memcpy(b, &scale, 2); memcpy(b + 2, &minimum, 2);
    for (int i = 0; i < 4; ++i) { b[4 + i] = 1; b[8 + i] = uint8_t(factor | (factor >> 4) << 6); b[12 + i] = uint8_t(1 | (factor & 15) << 4); }
}
static int lane_of(int m, int n) { return ((m & 3) << 1) | ((m & 4) << 2) | ((n >> 1) & 1) | ((n & 4) << 1); }

int main() {
    const Order & o = orders().at(0);
    const Chip chip;
    // every FP16 number that is not too large, with every factor, in blocks of a large matrix
    Tensor t; t.type = "Q4_K"; t.ne[0] = 256*64; t.ne[1] = 31744;
    std::vector<uint8_t> file(size_t(64)*31744*144), made(o.bytes(t)), again(file.size());
    size_t refused = 0;
    for (size_t i = 0; i < file.size(); i += 8) { const uint64_t v = next(); memcpy(&file[i], &v, 8); }
    for (int n = 0; n < 31744; ++n) for (int f = 0; f < 64; ++f) {
        uint16_t v = uint16_t(n); __fp16 x; memcpy(&x, &v, 2);
        const bool fits = f ? std::isfinite(float(__fp16(float(x)*f))) : n == 0;
        head(&file[(size_t(n)*64 + f)*144], uint16_t(0x1000 + next()%4096), fits ? v : 0, fits ? f : 1);
        refused += !fits;
    }
    check(o.fits(t, file.data()), "a file with equal scales fits");
    auto start = std::chrono::steady_clock::now();
    o.make(chip, t, file.data(), made.data());
    const double ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count()*1e3;
    o.back(chip, t, made.data(), again.data());
    check(again == file, "the file's bytes come back");
    printf("%zu blocks with every minimum and factor (%zu too large, left out), %.0f MB in %.0f ms\n", file.size()/144, refused, file.size()/1e6, ms);
    // places, as in the .metalh
    const size_t blocks = 64, tiles = blocks*31744/16;
    for (int i = 0; i < 200000; ++i) {
        const size_t row = next()%31744, k = next()%(blocks*256), b = k/256, in = k%256;
        const uint8_t * from = &file[(row*blocks + b)*144];
        const int right = from[16 + in/64*32 + in%32] >> (in%64/32*4) & 15;
        const uint32_t * lanes = (const uint32_t *) &made[(row/16*blocks + b)*2048];
        const int got = lanes[(in/64*32 + lane_of(row%8, in%32/4))*4 + row%16/8*2 + in%64/32] >> (in%8*4) & 15;
        const __fp16 * pair = (const __fp16 *) &made[tiles*2048] + ((row/16*blocks + b)*16 + row%16)*2;
        __fp16 d[2]; memcpy(d, from, 4);
        if (got != right || float(pair[0]) != float(d[0]) || float(pair[1]) != float(__fp16(float(d[1])*(from[8] & 63)))) { check(false, "code and pair lie where the kernels look"); break; }
    }
    // refused
    for (int at : {4, 7, 8, 11, 12, 15}) { auto other = file; other[size_t(12345)*144 + at] ^= at < 8 ? 2 : 16; check(!o.fits(t, other.data()), "another scale is refused"); }
    Tensor odd = t; odd.ne[1] = 31743; check(!o.fits(odd, file.data()), "outputs that are no multiple of 16 are refused");
    Tensor type = t; type.type = "Q5_K"; check(!o.fits(type, file.data()), "another type is refused");
    puts(wrong ? "FAILED" : "all right");
    return wrong != 0;
}
