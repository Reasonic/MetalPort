// Helpers for the plain ways: products straight from the file's order, one SIMD group for each result.
#pragma once
#include "core.h"

namespace core {

constexpr MTLSize LANES = {32, 1, 1};
inline MTLSize groups(int64_t a, int b = 1) { return MTLSizeMake(size_t(a), size_t(b), 1); }

// out[row*to + output] = the weights' row `output` times x[row*from ...], for all rows of the check. Its kernel is "plain_product_" + type
struct Product { uint32_t inputs, from, to; };
inline void product(Encoder & e, const char * name, const Tensor & w, Span x, int from, Span out, int to) {
    e.step(name, ("plain_product_" + w.type).c_str(), {w.data, x, out}, groups(w.ne[1]), LANES, Product{uint32_t(w.ne[0]), uint32_t(from), uint32_t(to)});
}
struct Pieces {                                     // of scratch, in values of 4 bytes
    Span at;
    Span operator()(int64_t n) { const Span s = at; at = at + (size_t(n)*4 + 255)/256*256; return s; }
};
inline bool always(const Chip &, const Layer &) { return true; }

}  // namespace core
