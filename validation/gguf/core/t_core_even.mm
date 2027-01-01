// t_core_even MODEL.gguf: the order q3.even on the processor, for every Q4_K matrix of a file whose name has "ffn_". Opens each block again as the kernel does (written here a second time) and checks that every
// weight got the level nearest to the file's number, which also proves the places. Says how far the weights are above the error. No GPU.
// clang++ -std=c++20 -O2 -fobjc-arc -Imetalport/gguf/core validation/gguf/core/t_core_even.mm metalport/gguf/core/{q3_even,engine,file}.mm -framework Foundation -framework Metal -framework IOKit
#include "engine.h"
#include <atomic>
#include <chrono>
#include <cmath>
#include <cstring>
using namespace core;
int main(int, char ** argv) {
    const File file(argv[1]);
    const Order * order = nullptr;
    for (const auto & o : orders()) if (!strcmp(o.name, "q3.even")) order = &o;
    size_t matrices = 0, refused = 0, wrong = 0, bytes = 0; double worst = 1e9, seconds = 0; uint64_t sum = 0;
    for (const auto & [name, place] : file.tensors) {
        if (place.type != "Q4_K" || name.find("ffn_") == std::string::npos) continue;
        Tensor t; t.type = place.type; std::copy(place.ne, place.ne + 3, t.ne);
        std::vector<uint8_t> from(place.bytes);
        file.read(place, from.data());
        ++matrices;
        if (!order->fits(t, from.data())) { ++refused; printf("%s does not fit\n", name.c_str()); continue; }
        std::vector<uint8_t> to(order->bytes(t));
        const auto begin = std::chrono::steady_clock::now();
        order->make({}, t, from.data(), to.data());
        seconds += std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count();
        for (size_t i = 0; i + 8 <= to.size(); i += 8) { uint64_t x; memcpy(&x, to.data() + i, 8); sum = (sum ^ x)*0x9e3779b97f4a7c15u; sum ^= sum >> 29; }
        const size_t along = size_t(t.ne[0]/256), n = along*size_t(t.ne[1]*t.ne[2]/32);
        bytes += to.size();
        std::atomic<size_t> bad{0}; std::atomic<size_t> * B = &bad; const uint8_t * F = from.data(), * T = to.data();
        std::vector<double> off(n), all(n); double * O = off.data(), * A = all.data();
        dispatch_apply(n, DISPATCH_APPLY_AUTO, ^(size_t b) {
            const uint8_t * u = T + b*3200; uint8_t level[32][256];
            for (uint32_t tile = 0; tile < 8; ++tile) for (uint32_t lane = 0; lane < 32; ++lane) {
                uint32_t w[4]; memcpy(w, u + 128 + (tile*32 + lane)*12, 12);
                w[3] = (w[0] >> 3 & 0x11111111u) | (w[1] >> 3 & 0x11111111u) << 1 | (w[2] >> 3 & 0x11111111u) << 2;
                for (uint32_t j = 0; j < 4; ++j) for (uint32_t i = 0; i < 8; ++i) {
                    const uint32_t four = (j >> 1) + ((i & 3) << 1), in = (j & 1)*2 + (i >> 2);      // numbers 4*four + in of the lane
                    level[(lane >> 1 & 3) + (lane >> 4 & 1)*4 + (four & 3)*8][tile*32 + (four >> 2)*16 + (lane >> 3 & 1)*8 + (lane & 1)*4 + in] = w[j] >> 4*i & 7;
                }
            }
            size_t no = 0;
            for (size_t o = 0; o < 32; ++o) {
                const uint8_t * is = F + ((b/along*32 + o)*along + b%along)*144;
                __fp16 d[2], pair[2]; memcpy(d, is, 4); memcpy(pair, u + 4*o, 4);
                const double step = pair[0], low = double(d[1])*(is[8] & 63);
                for (size_t i = 0; i < 256; ++i) {
                    const double right = double(d[0])*(is[16 + i/64*32 + i%32] >> (i%64/32*4) & 15) - low, got = step*(level[o][i] - 3.5) + double(pair[1]), e = got - right;
                    if ((e > step*.505 && level[o][i] > 0) || (e < -step*.505 && level[o][i] < 7)) ++no;        // another level would be nearer. The half percent is for the rounding to FP16
                    O[b] += e*e; A[b] += right*right;
                }
            }
            if (no) *B += no;
        });
        double o = 0, a = 0; for (size_t i = 0; i < n; ++i) { o += off[i]; a += all[i]; }
        const double db = 10*std::log10(a/o); worst = std::min(worst, db); wrong += bad;
        if (matrices <= 3 || bad) printf("%s: %.1f dB above the error, %zu wrong\n", name.c_str(), db, size_t(bad));
    }
    printf("%zu matrices, %zu refused, %.2f GB in this order. %zu weights have not the nearest level. The worst matrix is %.1f dB above the error. Made in %.0f ms a matrix, sum %016llx\n", matrices, refused, bytes/1e9, wrong, worst, 1e3*seconds/double(std::max<size_t>(1, matrices)), (unsigned long long) sum);
    return wrong || refused;
}
