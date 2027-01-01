// Qwen4's draft, DFlash2 like Muse's: 5 layers that guess 7 tokens in one pass. Here stands only what differs from muse_draft.h: sizes, places and the end of a round.
//
//   qdraft.fuse, .keys, .take, .start, .join, .attention, .feed, .join ... .words, .pairs    as the draft.* of Muse
//   qdraft.prompt                 fuse, keys and take in one, for all rows of a piece of a prompt
//   draft_copy, draft_luck        Muse's own kernels
//   qdraft.chain                  the guesses as a chain, and how many of them are worth a row. Qwen4's states and n-gram rows can't do a tree
//
// - taken: what the delta net or attention of these layers reads, so the mixed input, not the streams' mean: with the mean the draft guesses much worse (docs/DFLASH2.md).
// - Attention is causal: a place sees itself, the places before it, and the window.
// - 8-bit weights in the file's order.
// Nothing here can change an answer, only how many guesses are right.
#pragma once
#include "qwen4.h"

namespace qwen4_draft {

using core::ROWS, core::CHATS, core::BLOCK, core::Span;
constexpr int LAYERS = 5, PLACES = 8, WIDTH = qwen4::WIDTH, INNER = 6144, TOKENS = qwen4::TOKENS;
constexpr int HEADS = 16, SHARED = 2, HEAD = 128;       // 8 heads of q use one of k and v
constexpr int TAKEN = 5, TAKEN_LAYERS[TAKEN] = {20, 24, 28, 32, 36};
constexpr int WINDOW = 2048, GROUP = 16, GROUPS = WIDTH/GROUP, RANK = 256, BEST = 16;
constexpr float EPS = 1e-6f, ROPE = 1e7f;
constexpr int CONTROL = 248044, MASK = 248077;

// A chat keeps of a token, in blocks as Muse's draft: a layer's share is keys of head 0 and 1, then values, each [BLOCK][HEAD] in FP16
constexpr size_t SHARE = size_t(BLOCK)*HEAD*SHARED*2*2;

struct Places : qwen4::Places {         // input, input16, scores and scratch as there. owed: [PLACES][WIDTH]
    Span stream, sum2;      // [PLACES][WIDTH]  the stream, and what a join makes of it. The engine swaps them
    Span taken[TAKEN];      // [ROWS][WIDTH]    FP32. The target's mixes write their `input` here
    Span sum;               // [ROWS][WIDTH]
    Span fresh;             // [LAYERS][2*SHARED][ROWS][HEAD]    FP16
    bool text = false;      // for take: every row is taken, from the chat's row `from` on. qdraft.prompt has one chat, and its rows begin there too
    int from = 0;
    Span table[CHATS];
    int chat = 0;
    Span next;              // Line
    Span mix;               // [2][PLACES][4][GROUPS]
    int turn = 0;
    Span ids, unary, pairs; // [PLACES][BEST], the same, [PLACES][BEST][BEST]
    const core::Way * table_way = nullptr;
    const qwen4::Layer * table_layer = nullptr;
    enum { FIRST, MIDDLE, LAST } join = FIRST;
    const qwen4::Layer * before = nullptr;
    Span norm;              // for a join: weights of the coming norm
                            // `second`, for keys: false for the products, true for what follows them. The engine waits between the two
    bool feed = false;      // for a join: the feed-forward product comes next, not attention
    Span learnt;            // for chain: the chat's Learnt (chain.metal)
    Span wide;              // for prompt: [rows][WIDE bytes], the target's scratch
    static constexpr size_t WIDE = TAKEN*WIDTH*2 + WIDTH*4 + WIDTH*2;
    const qwen4::Layer * layers = nullptr;      // for prompt: all of them
};
using Layer = qwen4::Layer;
template<class F> core::Way::Encode steps(F f) { return core::steps_for<Layer, Places>(f); }

}  // namespace qwen4_draft
