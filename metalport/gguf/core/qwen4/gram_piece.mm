// The ways of Qwen4's n-gram layer with tiles (gram_piece.metal), for 1 row up to a piece of a prompt. Fast mode: the inputs and weights of both products are FP16.
#include "../qwen4.h"
#include "piece.h"

namespace qwen4 { namespace {
using namespace core;

Way way(const char * name, bool unit, double error) {
    std::vector<std::string> functions{"gram_piece_window", "gram_piece_gate", "gram_piece_conv", "gram_piece_conv_tree", "gram_piece_front", "plain_gram_front"};
    for (const auto & f : tile_names(product_name("BF16", unit), unit ? 16 : 8)) functions.push_back(f);
    return {"qwen4.ngram", name, false, 1, WIDEST, false, {}, functions,
        [=](const Chip & c, const core::Layer & l) { return (unit ? c.unit : c.matrices) && l["ple_key"].type == "BF16" && l["ple_value"].type == "BF16" && l["ple_conv1d"].type == "F16"; },
        steps([=](Encoder & e, const Layer & l, const Places & p, int rows) {
            constexpr int ALL = STREAMS*WIDTH;
            constexpr size_t F = 4;
            const MTLSize threads = MTLSizeMake(128, 1, 1);
            const bool piece_of_prompt = rows > ROWS;           // one chat, and its rows stay in scratch
            const int room = (rows + 15)/16*16;
            Pieces piece{p.scratch};
            const Span key = piece(int64_t(room)*ALL), value = piece(int64_t(room)*WIDTH), own = piece_of_prompt ? piece(int64_t(GRAMS + rows)*ALL) : Span{};
            const auto window = [&](const Keep & k, const Guest & g) { return piece_of_prompt ? own : k.grams[g.turn]; };
            piece_product(e, "ngram.key", l["ple_key"], p.grams, WIDTH, key, ALL, rows, unit);
            piece_product(e, "ngram.value", l["ple_value"], p.grams, WIDTH, value, WIDTH, rows, unit);
            each(e, p, [&](const Keep & k, const Guest & g, Span) { e.step("ngram.window", "gram_piece_window", {k.grams[1 - g.turn], window(k, g)}, groups(STREAMS, GRAMS), threads); });
            e.wait();
            each(e, p, [&](const Keep & k, const Guest & g, Span) {
                const size_t row = size_t(g.row)*F;
                e.step("ngram.gate", "gram_piece_gate", {p.streams + row*ALL, p.owed + row*WIDTH, p.amount + row*STREAMS, key + row*ALL, value + row*WIDTH, l["ple_norm_key"].data, l["ple_norm_query"].data, l["ple_norm_conv"].data,
                    p.added + row*ALL, window(k, g)}, groups(STREAMS, g.rows), threads);
            });
            e.wait();
            each(e, p, [&](const Keep & k, const Guest & g, Span lines) {
                const size_t row = size_t(g.row)*F;
                e.step("ngram.conv", g.tree ? "gram_piece_conv_tree" : "gram_piece_conv", {window(k, g), l["ple_conv1d"].data, lines, p.added + row*ALL, p.owed + row*WIDTH}, groups(STREAMS, g.rows), threads);
                if (piece_of_prompt) e.step("ngram.front", "gram_piece_front", {own, k.grams[g.turn]}, groups(STREAMS, GRAMS), threads);
            });
            if (piece_of_prompt) return;
            e.wait();               // up to 16 rows the same place is read and written, and only after a prompt
            each(e, p, [&](const Keep & k, const Guest & g, Span) { e.step("ngram.front", "plain_gram_front", {k.grams[g.turn]}, groups(ALL/256), LANES); });
        }), error, 1 << 30, WIDEST};
}
const Register unit(way("qwen4.ngram.tiles_unit", true, 3e-3)), tiles(way("qwen4.ngram.tiles", false, 3e-3));
} }
