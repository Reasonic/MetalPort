// INT8 products on the chip's other units: the Neural Engine, and the matrix unit of the processor cores (from the M4 on). No model of text in here.
//
// Both calculate the same whole sums: tokens x [N][K] times weights w [M][K], both INT8, give y [N][M] in FP16 = sum/32768. Who made the bytes scales
// the result afterwards.
#pragma once
#include "core.h"
#include <atomic>
#include <chrono>
#include <cstdlib>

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
void cores_product(int K, int M, int N, const int8_t * x, const int8_t * w, __fp16 * y);     // panels. M: a multiple of 32, N: of 16
// Rows of a weight in the order q4.rows32 as INT8 lines [rows][K]. first and rows: multiples of 32. scales: of all rows, a row's INT8 step
void rows32_int8(const uint8_t * from, int K, int first, int rows, const float * scales, int8_t * to);
// The same without a matrix unit, slow: for tests.
void plain_product(int K, int M, int N, const int8_t * x, const int8_t * w, __fp16 * y);     // lines, not panels

// Behind a product that failed twice, the GPU reads alone for ten minutes. Then the Neural Engine gets another try. CORE_NEURAL_REST=seconds: for tests
class Rest {
public:
    void begin() { since = now(); }
    void end() { since = 0; }
    bool over() const { const double from = since; return from == 0 || now() - from > (getenv("CORE_NEURAL_REST") ? atof(getenv("CORE_NEURAL_REST")) : 600); }
private:
    static double now() { return std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
    std::atomic<double> since{0};
};

}  // namespace core
