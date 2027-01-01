// What Qwen4's draft does behind a piece of a prompt, for all its rows at once: in sets of ROWS the chip would wait five times for every 16 tokens. Keys and values go straight to the chat's blocks.
// Rounded to FP16: the inputs of the products.
#include "../qwen4_draft.h"
#include "../qwen4/piece.h"

namespace qwen4_draft { namespace {
using namespace core;

Way way(const char * name, bool unit) {
    std::vector<std::string> functions{"qdraft_piece_inputs", "qdraft_piece_norm", "qdraft_piece_store"};
    for (const auto & f : qwen4::tile_names(qwen4::product_name("Q8_0", unit), unit ? 16 : 8)) functions.push_back(f);
    return {"qdraft.prompt", name, false, 1, WIDEST, false, {}, functions, [=](const Chip & c, const core::Layer & end) { return (unit ? c.unit : c.matrices && !c.unit) && end["fc"].type == "Q8_0"; },
        steps([=](Encoder & e, const Layer & end, const Places & p, int rows) {
            constexpr int FEW = SHARED*HEAD;
            constexpr size_t F = 4;
            constexpr MTLSize COLUMNS = {128, 1, 1};
            const size_t room = size_t(rows + 15)/16*16;        // the products may write so many rows
            // [room][TAKEN][WIDTH] in FP16, and later in its place [room][LAYERS][2*FEW], which is smaller. Then [room][WIDTH] in FP32 and in FP16
            const Span inputs = p.wide, products = p.wide, sum = inputs + room*TAKEN*WIDTH*2, normed = sum + room*WIDTH*F;
            static_assert(LAYERS*2*FEW*F <= TAKEN*WIDTH*2 && Places::WIDE == TAKEN*WIDTH*2 + WIDTH*F + WIDTH*2);
            e.step("qdraft.prompt.inputs", "qdraft_piece_inputs", {p.taken[0], p.taken[1], p.taken[2], p.taken[3], p.taken[4], inputs}, groups(TAKEN, rows), COLUMNS);
            e.wait();
            qwen4::piece_product(e, "qdraft.prompt.fuse", end["fc"], inputs, TAKEN*WIDTH, sum, WIDTH, rows, unit);
            e.wait();
            e.step("qdraft.prompt.norm", "qdraft_piece_norm", {sum, end["enc.output_norm"].data, normed}, groups(rows), COLUMNS);
            e.wait();
            for (int i = 0; i < LAYERS; ++i) {
                qwen4::piece_product(e, "qdraft.prompt.k", p.layers[i]["attn_k"], normed, WIDTH, products + size_t(i)*2*FEW*F, LAYERS*2*FEW, rows, unit);
                qwen4::piece_product(e, "qdraft.prompt.v", p.layers[i]["attn_v"], normed, WIDTH, products + size_t(i*2 + 1)*FEW*F, LAYERS*2*FEW, rows, unit);
            }
            e.wait();
            e.chat(0);
            for (uint32_t i = 0; i < LAYERS; ++i) {
                struct { uint32_t layer, layers, from; } a = {i, LAYERS, uint32_t(p.from)};
                e.step("qdraft.prompt.store", "qdraft_piece_store", {products, p.layers[i]["attn_k_norm"].data, p.table[0]}, groups(2*SHARED, rows), LANES, a);
            }
            e.chat(-1);
        }), 1e-2, 1 << 30, WIDEST};
}
const Register unit(way("qdraft.prompt.unit", true)), tiles(way("qdraft.prompt.tiles", false));
} }
