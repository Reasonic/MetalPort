// INT8 products on the chip's other units: the Neural Engine, and the matrix unit of the processor cores (from the M4 on). No model of text in here.
//
// Both calculate the same whole sums: tokens x [N][K] times weights w [M][K], both INT8, give y [N][M] in FP16 = sum/32768. Who made the bytes scales
// the result afterwards.
#pragma once
#include "core.h"

@class MLMultiArray, MLModel;

namespace core {

// Memory that GPU, processor and Neural Engine use without a copy: [lines][values], INT8 or FP16, without gaps.
struct Shared {
    Span span;
    void * base = nullptr;
    MLMultiArray * array = nil;
    int lines = 0, values = 0;
    static Shared make(id<MTLDevice> device, int lines, int values, bool bytes);    // nothing in it (base is nullptr) if the system can't
    explicit operator bool() const { return base; }
};

// A Core ML model for one size, from validation/gguf/t_muse_ane. Needs macOS 26, which takes INT8 inputs.
struct Neural {
    int K = 0, M = 0, N = 0, whole = 0;         // columns, rows it calculates, tokens, and rows of weights it is given: it uses the last M of them
    bool load(const std::string & folder);      // false: not there, older macOS, or a part of it would not run on the Neural Engine
    bool run(const Shared & x, const Shared & w, const Shared & y) const;
private:
    MLModel * model = nil;
};

// The processor's matrix unit. Rows, and tokens, in panels: [16 lines][K/4][line][4 columns].
bool cores_ready();
void cores_pack(int K, int lines, const int8_t * from, int8_t * to);                // lines: a multiple of 16
void cores_product(int K, int M, int N, const int8_t * x, const int8_t * w, __fp16 * y);     // panels. M and N: multiples of 32
// The same without a matrix unit, slow: for tests.
void plain_product(int K, int M, int N, const int8_t * x, const int8_t * w, __fp16 * y);     // lines, not panels

}  // namespace core
