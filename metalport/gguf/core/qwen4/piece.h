// For ways that take long pieces of a prompt: rows in tiles, and whole products with them (piece.metal, piece_unit.metal). One pipeline for a size of tile, whatever the piece's length is.
#pragma once
#include "../engine.h"
#include "../plain.h"

namespace qwen4 {

// One step for all whole tiles of 32 rows, and one for the rest, which is a tile of 8, 16 or 24 rows, or 16 on a matrix unit (by = 16). f(rows of a tile, first row, tiles)
template<class F> void in_tiles(int rows, int by, F f) {
    if (rows >= 32) f(32, 0, rows/32);
    if (rows%32) f((rows%32 + by - 1)/by*by, rows/32*32, 1);
}
inline std::vector<std::string> tile_names(const std::string & name, int by) { std::vector<std::string> v; for (int n = by; n <= 32; n += by) v.push_back(name + std::to_string(n)); return v; }
// For Way::functions: tile_names(product_name("Q8_0", unit), unit ? 16 : 8). Q8_0, Q6_K and Q5_K take inputs in FP16, BF16 takes them in FP32
inline std::string product_name(const std::string & type, bool unit) { return std::string(unit ? "piece_unit_" : "piece_") + (type == "BF16" ? "wide_" : "") + type + "_"; }

// What a thread group of piece.metal or piece_unit.metal calculates at once
inline int outputs_at_once(const std::string & type, bool unit) { return unit ? 32 : type == "Q5_K" ? 8 : 16; }

// The numbers of a product's kernel: inputs, values from a row of x to the next, the same for the result, bytes of a row of weights
struct PieceNumbers { int32_t inputs, from, to, line; };
inline PieceNumbers piece_numbers(const core::Tensor & w, int from, int to) { return {int32_t(w.ne[0]), from, to, int32_t(core::row_bytes(w.type, w.ne[0]))}; }
// out[row*to + output] = the weights' row `output` times x[row*from ...]. x is FP16 for Q8_0, Q6_K and Q5_K, FP32 for BF16, out is FP32. The number of outputs is a multiple of 32. Doesn't wait.
// Up to 7 rows behind the last one are calculated and written too, 15 on a matrix unit, and as many of x are read
inline void piece_product(core::Encoder & e, const char * name, const core::Tensor & w, core::Span x, int from, core::Span out, int to, int rows, bool unit) {
    const PieceNumbers p = piece_numbers(w, from, to);
    const size_t bytes = w.type == "BF16" ? 4 : 2;
    in_tiles(rows, unit ? 16 : 8, [&](int n, int first, int tiles) {
        e.step(name, (product_name(w.type, unit) + std::to_string(n)).c_str(), {w.data, x + size_t(first)*size_t(from)*bytes, out + size_t(first)*size_t(to)*4}, core::groups(w.ne[1]/outputs_at_once(w.type, unit), tiles), MTLSizeMake(unit ? 128 : 256, 1, 1), p);
    });
}

}  // namespace qwen4
