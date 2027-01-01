// The order q4.tiles16 on the processor, with made-up weights: nothing is lost, every code and pair lies where q4_tiles16.metalh says, every minimum
// comes back, also where it is far from 7.5 scales, and files with other scales are refused. With a model: every Q4_K matrix of it comes back, how
// many blocks stand in the list, and how far the weights are off. No GPU.
// clang++ -std=c++20 -O2 -fobjc-arc -framework Foundation -framework Metal -framework IOKit validation/gguf/core/t_core_tiles16.mm metalport/gguf/core/{engine,file,q4_tiles16}.mm -o t_core_tiles16
// ./t_core_tiles16 [MODEL.gguf]
#include "../../../metalport/gguf/core/engine.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>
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

// Every Q4_K matrix of a model
static void model(const Order & o, const char * path) {
    const File file(path);
    struct Sum { int matrices = 0, others = 0; size_t blocks = 0, listed = 0; double weights = 0, now = 0, minimum = 0; };
    std::map<std::string, Sum> sums;
    std::vector<uint8_t> bytes, made, again;
    double ms = 0;
    for (const auto & [name, place] : file.tensors) {
        if (place.type != "Q4_K") continue;
        Tensor t; t.type = place.type; for (int i = 0; i < 3; ++i) t.ne[i] = place.ne[i];
        const size_t dot = name.find('.', 4);
        Sum & sum = sums[name.compare(0, 4, "blk.") ? name : name.substr(dot + 1)];
        ++sum.matrices;
        bytes.resize(place.bytes); file.read(place, bytes.data());
        if (!o.fits(t, bytes.data())) { ++sum.others; continue; }
        made.resize(o.bytes(t)); again.assign(place.bytes, 0);
        const auto start = std::chrono::steady_clock::now();
        o.make(Chip(), t, bytes.data(), made.data());
        ms += std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count()*1e3;
        o.back(Chip(), t, made.data(), again.data());
        if (again != bytes) { ++wrong; printf("WRONG: %s does not come back\n", name.c_str()); }
        const size_t all = place.bytes/144, along = size_t(place.ne[0])/256;
        const __fp16 * pairs = (const __fp16 *) &made[all*128];
        for (size_t n = 0; n < all; ++n) {
            __fp16 d[2]; memcpy(d, &bytes[n*144], 4);
            const size_t row = n/along, at = (row/16*along + n%along)*16 + row%16;
            const double scale = d[0], least = double(d[1])*(bytes[n*144 + 8] & 63), got = 7.5*double(pairs[2*at]) - double(pairs[2*at + 1]), old = double(__fp16(least));
            sum.now += 256*(got - least)*(got - least); sum.minimum += 256*(old - least)*(old - least);
            sum.listed += made[all*132 + at] >> 6 == 3;
            if (n%16 == 0) for (int i = 0; i < 256; ++i) { const double w = scale*(bytes[n*144 + 16 + size_t(i/2)] >> (i%2*4) & 15) - least; sum.weights += 16*w*w; }
        }
        sum.blocks += all;
    }
    size_t blocks = 0, listed = 0;
    printf("%-36s matrices  refused      blocks  in the list  error of the weights, of their length: with the rest  with a rounded minimum\n", "");
    for (const auto & [name, s] : sums) { printf("%-36s %8d %8d %11zu %12zu %54.1e %23.1e\n", name.c_str(), s.matrices, s.others, s.blocks, s.listed, std::sqrt(s.now/s.weights), std::sqrt(s.minimum/s.weights)); blocks += s.blocks; listed += s.listed; }
    printf("%zu blocks, %zu in lists. Making all: %.0f ms\n", blocks, listed, ms);
}

int main(int argc, char ** argv) {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    const Order & o = *std::find_if(orders().begin(), orders().end(), [](const Order & x) { return std::string(x.name) == "q4.tiles16"; });
    const Chip chip;
    // every FP16 number that is not too large, with every factor, in blocks of a large matrix
    Tensor t; t.type = "Q4_K"; t.ne[0] = 256*64; t.ne[1] = 31744;
    std::vector<uint8_t> file(size_t(64)*31744*144), made(o.bytes(t)), again(file.size());
    size_t refused = 0;
    for (size_t i = 0; i < file.size(); i += 8) { const uint64_t v = next(); memcpy(&file[i], &v, 8); }
    for (int n = 0; n < 31744; ++n) for (int f = 0; f < 64; ++f) {
        uint16_t v = uint16_t(n); __fp16 x; memcpy(&x, &v, 2);
        const bool fits = f ? std::isfinite(float(__fp16(float(x)*f))) : n == 0;
        // a scale of a fifth to a tenth of the minimum, as weights around zero have it. Some blocks have a minimum that is small beside the scale
        const bool rare = n > 1024 && n%496 == 0 && f && float(x)*f < 1000;
        const __fp16 scale = !fits || !f ? __fp16(0.01f) : __fp16(float(x)*f/(rare ? 0.3f : 5 + float(next()%5000)/1000));
        uint16_t s; memcpy(&s, &scale, 2);
        head(&file[(size_t(n)*64 + f)*144], s, fits ? v : 0, fits ? f : 1);
        refused += !fits;
    }
    check(o.fits(t, file.data()), "a file with equal scales fits");
    auto start = std::chrono::steady_clock::now();
    o.make(chip, t, file.data(), made.data());
    const double ms = std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count()*1e3;
    o.back(chip, t, made.data(), again.data());
    check(again == file, "the file's bytes come back");
    size_t listed = 0;
    for (size_t i = 0; i < file.size()/144; ++i) listed += made[file.size()/144*132 + i] >> 6 == 3;
    check(listed > 0, "some blocks stand in the list");
    printf("%zu blocks with every minimum and factor (%zu too large, left out), %zu of them in the list, %.0f MB in %.0f ms\n", file.size()/144, refused, listed, file.size()/1e6, ms);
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
        if (got != right || float(pair[0]) != float(d[0]) || float(pair[1]) != float(__fp16(7.5*double(d[0]) - double(d[1])*(from[8] & 63)))) { check(false, "code and pair lie where the kernels look"); break; }
    }
    // refused
    for (int at : {4, 7, 8, 11, 12, 15}) { auto other = file; other[size_t(12345)*144 + at] ^= at < 8 ? 2 : 16; check(!o.fits(t, other.data()), "another scale is refused"); }
    Tensor odd = t; odd.ne[1] = 31743; check(!o.fits(odd, file.data()), "outputs that are no multiple of 16 are refused");
    Tensor type = t; type.type = "Q5_K"; check(!o.fits(type, file.data()), "another type is refused");
    auto many = file;
    for (size_t i = 0; i < 40000; ++i) head(&many[i*144], 0x3c00, uint16_t(0x1000 + i%4096), 1 + int(i%63));
    check(!o.fits(t, many.data()), "more blocks than the list has room for are refused");
    file = made = again = many = {};
    if (argc > 1) model(o, argv[1]);
    puts(wrong ? "FAILED" : "all right");
    return wrong != 0;
}
