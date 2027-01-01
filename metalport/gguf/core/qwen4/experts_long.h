// What tests and trials may change in the way of Qwen4's experts for a piece of a prompt (experts_long.mm).
#pragma once
#include "../plain.h"
#include "../qwen4.h"

namespace qwen4 {

struct LongForm {
    int whole = 0;          // CORE_LONG_WHOLE=8 or 16: gate and up with whole weights, the scale inside, and so many outputs for a thread group (experts_products.metal). 0: with a scale behind each 32 inputs
    bool fine = false;      // CORE_LONG_FINE=1: down keeps scale and minimum in FP32 until the weight is made, so that only the weight is rounded to FP16
};
extern LongForm long_form;

// The places of the steps between the input and the output, in Places::scratch
struct LongPlaces {
    static constexpr size_t TILES = 512, SORTED = 2*4*12 + 4*TILES*12 + 2*core::WIDEST*CHOSEN*4;       // as `Sorted` in the kernels: first the thread groups of each size of tile, for gate and up and for down
    core::Span logits, gate, share, list, both, shared, middle, down, users;
    LongPlaces(core::Span scratch, int rows);
};

}  // namespace qwen4
