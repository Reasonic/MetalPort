// t_core_rows32 MODEL.gguf: the order q4.rows32 on the processor, for every Q4_K matrix of a file. Each code and scale has to be the file's, each rest the nearest FP16
// number, and the weights that kernels get from them (rounded to FP16) are compared with the file's. No GPU.
// clang++ -std=c++17 -O2 -fobjc-arc -Imetalport/gguf/core validation/gguf/core/t_core_rows32.mm metalport/gguf/core/{q4_rows32,engine,file}.mm -framework Foundation -framework Metal -framework IOKit
#include "engine.h"
#include <atomic>
#include <cmath>
#include <cstring>
using namespace core;
int main(int, char ** argv) {
    const File file(argv[1]);
    const Order * order = nullptr;
    for (const auto & o : orders()) if (!strcmp(o.name, "q4.rows32")) order = &o;
    size_t matrices = 0, refused = 0, wrong = 0, bytes = 0; double worst = 0;
    for (const auto & [name, place] : file.tensors) {
        if (place.type != "Q4_K") continue;
        Tensor t; t.type = place.type; std::copy(place.ne, place.ne + 3, t.ne);
        std::vector<uint8_t> from(place.bytes);
        file.read(place, from.data());
        ++matrices;
        if (!order->fits(t, from.data())) { ++refused; printf("%s does not fit\n", name.c_str()); continue; }
        std::vector<uint8_t> to(order->bytes(t));
        bytes += to.size();
        order->make({}, t, from.data(), to.data());
        const size_t along = size_t(t.ne[0]/256), rows = size_t(t.ne[1]*t.ne[2]);
        std::atomic<size_t> bad{0}; std::atomic<size_t> * B = &bad;
        std::vector<double> off(rows), all(rows); double * O = off.data(), * A = all.data();
        const uint8_t * F = from.data(), * T = to.data();
        dispatch_apply(rows, DISPATCH_APPLY_AUTO, ^(size_t r) {
            for (size_t b = 0; b < along; ++b) {
                const uint8_t * is = F + (r*along + b)*144, * at = T + (r/32*along + b)*4224;
                __fp16 d[2], pair[2]; memcpy(d, is, 4); memcpy(pair, at + 4096 + r%32*4, 4);
                const double minimum = double(d[1])*(is[8] & 63);
                if (float(pair[0]) != float(d[0]) || float(pair[1]) != float(__fp16(7.5*double(d[0]) - minimum))) ++*B;
                for (size_t i = 0; i < 256; ++i) {
                    const int code = is[16 + i/64*32 + i%32] >> (i%64/32*4) & 15;
                    if (code != (at[i/64*1024 + r%32*32 + i%32] >> (i%64/32*4) & 15)) ++*B;
                    const double right = double(d[0])*code - minimum, got = __fp16(float(code*0.5f - 3.75f)*float(__fp16(2*float(pair[0]))) + float(pair[1]));
                    O[r] += (got - right)*(got - right); A[r] += right*right;
                }
            }
        });
        double o = 0, a = 0; for (size_t r = 0; r < rows; ++r) { o += off[r]; a += all[r]; }
        worst = std::max(worst, std::sqrt(o/a)); wrong += bad;
    }
    printf("%zu matrices, %zu refused, %.2f GB in this order. %zu codes, scales or rests wrong. Weights in FP16 are off by at most %.1e of a matrix\n", matrices, refused, bytes/1e9, wrong, worst);
    return wrong || refused;
}
