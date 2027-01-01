// Qwen4's attention in the own engine: the weights' order, the steps and the Register line for attention.metal.
#if 0       // still for the interface before chats and trees (qwen4.h has changed). Comes back when it follows it
#include "../qwen4.h"
#include <cstring>
#include <dispatch/dispatch.h>
namespace qwen4 { namespace {
using namespace core;

// The row and the first column of an 8 x 8 matrix by the place in a tile, see gap_fetch: place = row*4 + column/2.
// A tile: 8 outputs x 256 inputs of Q8_0. N tiles of the same inputs lie behind each other, then the next 256 inputs, then the next 8*N outputs. Not one bit changes, and the size stays.
template<bool BACK> void tiles(const Tensor & t, const uint8_t * from, uint8_t * to, int N) {
    const size_t blocks = t.ne[0]/256, line = t.ne[0]/32*34;
    dispatch_apply(size_t(t.ne[1]/8), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t o) {
        for (size_t b = 0; b < blocks; ++b) {
            const size_t tile = ((o/N*blocks + b)*N + o%N)*2176;
            auto copy = [&](size_t file, size_t mine, size_t n) { if (BACK) memcpy(to + file, from + mine, n); else memcpy(to + mine, from + file, n); };
            for (int r = 0; r < 8; ++r) for (int u = 0; u < 8; ++u) {
                const size_t file = (o*8 + r)*line + (b*8 + u)*34; copy(file, tile + 2048 + r*16 + u*2, 2);
                for (int c = 0; c < 8; ++c) for (int s = 0; s < 4; ++s) copy(file + 2 + 4*c + s, tile + u/2*512 + (r*4 + c/2)*16 + u%2*8 + s*2 + c%2, 1);
            }
        } });
}
Order order(const char * name, int N) { return {name, [](const Tensor & t) { return size_t(t.ne[1]*(t.ne[0]/32*34)); },
    [=](const Chip &, const Tensor & t, const uint8_t * file, uint8_t * to) { tiles<false>(t, file, to, N); }, [=](const Chip &, const Tensor & t, const uint8_t * from, uint8_t * file) { tiles<true>(t, from, file, N); }}; }

struct Shape { int N = 2, B = 1, N2 = 2, B2 = 1, W = 4, parts = 8; };       // products: tiles and blocks of a SIMD group, the same for the output product, attention: SIMD groups, parts
Way attention(const char * name, Shape s) {
    auto fn = [](const char * what, int a, int b) { return std::string("gap_") + what + "_" + std::to_string(a) + (b ? "_" + std::to_string(b) : ""); };
    const std::string query = fn("query", s.N, s.B), value = fn("value", s.N, s.B), key = fn("key", s.N, 0), attend = fn("attend", s.W, 0), output = fn("output", s.N2, s.B2), order = "q8.tiles" + std::to_string(s.N), order2 = "q8.tiles" + std::to_string(s.N2);
    return {"qwen4.attention", name, false, 1, 8, false, {{"attn_q", order}, {"attn_k", order}, {"attn_v", order}, {"attn_output", order2}}, {query, value, key, "gap_index", "gap_block", attend, "gap_join", output},
        [](const Chip & c, const core::Layer &) { return c.matrices && !c.unit; },
        steps([=](Encoder & e, const Layer & l, const Places & p, int rows) {
            const Span raw = p.scratch, parts = raw + 8*8192*4, joined = parts + QUERIES*16*(8*256 + 16)*4; struct Product { int outputs, store; };
            e.step("attn.k", key.c_str(), {l["attn_k"].data, p.input, l["attn_k_norm"].data, l.keep.k}, SHARED, 512);       // first, as its two groups take the longest
            e.step("attn.q", query.c_str(), {l["attn_q"].data, p.input, raw}, MTLSizeMake(8192/8/s.N, 1, 1), MTLSizeMake(256/s.B, 1, 1), Product{8192, 0});
            e.step("attn.v", value.c_str(), {l["attn_v"].data, p.input, l.keep.v}, MTLSizeMake(512/8/s.N, 1, 1), MTLSizeMake(256/s.B, 1, 1), Product{512, 1});
            e.step("attn.index", "gap_index", {l["indexer.k_proj"].data, p.input, l.keep.index}, HEAD/8, 256);
            e.wait();
            e.step("attn.block", "gap_block", {l.keep.index, l["indexer.k_norm"].data, l.keep.blocks}, rows/BLOCK + 1, 32);
            e.step("attn.attend", attend.c_str(), {raw, l["attn_q_norm"].data, l.keep.k, l.keep.v, parts}, MTLSizeMake(s.parts, QUERIES, 1), MTLSizeMake(32*s.W, 1, 1));
            e.wait();
            e.step("attn.join", "gap_join", {parts, raw, joined}, MTLSizeMake(rows, QUERIES, 1), MTLSizeMake(64, 1, 1), s.parts);
            e.wait();
            e.step("attn.output", output.c_str(), {l["attn_output"].data, joined, p.owed}, MTLSizeMake(WIDTH/8/s.N2, 1, 1), MTLSizeMake(512/s.B2, 1, 1), Product{WIDTH, 0});
        }), 2e-3, 2048};          // does not choose blocks, so up to 2,048 tokens like the plain way
}
#ifndef GAP_TEST
const bool made = (orders().push_back(order("q8.tiles2", 2)), true);
const Register steps4(attention("qwen4.attention.tiles", {}));
#endif
} }
#endif
