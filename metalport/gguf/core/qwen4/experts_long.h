// What tests and trials may change in the way of Qwen4's experts for a piece of a prompt (experts_long.mm).
#pragma once
#include "../plain.h"
#include "../qwen4.h"

namespace qwen4 {

struct LongForm {
    int tiles = 30;         // CORE_LONG_TILES: bit i for tiles of 8*i rows. Those of 32 are always there
    int glu = 8;            // CORE_LONG_OUT="GLU DOWN INPUTS": outputs of a SIMD group for gate and up (8, 16), for down (16, 32), and down's inputs of a SIMD group (64, 128, 256)
    int down = 32, inputs = 64;
    bool whole = false;     // CORE_LONG_WHOLE=1: down with whole weights, scale and minimum inside (experts_down.metal). Then `down` and `inputs` mean nothing
    bool beside = true;     // CORE_LONG_BESIDE=0: the order of the rows is made alone, and not beside the shared expert
};
extern LongForm long_form;

// The places of the steps between the input and the output, in Places::scratch
struct LongPlaces {
    static constexpr size_t TILES = 512, SORTED = 2*4*12 + 4*TILES*12 + 2*core::WIDEST*CHOSEN*4;       // as `Sorted` in the kernels: first the thread groups of each size of tile, for glu and for down
    core::Span logits, gate, share, list, both, shared, middle, sums, down, users;
    LongPlaces(core::Span scratch, int rows);
};

}  // namespace qwen4
