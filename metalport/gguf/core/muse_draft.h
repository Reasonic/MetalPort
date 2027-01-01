// Muse's draft, DFlash2: 5 layers that guess 15 tokens in one pass, or 7 with a shorter one. Its sizes, places, and what a chat keeps for it.
//
// A round, behind the target's check N and the choice of its tokens:
//   draft.fuse       the five inputs of the target's layers -> one sum. Can run as soon as each layer has its input, before it is known what is accepted
//   draft.keys       the sum -> norm -> keys and values of all 5 layers, in `fresh`
//   draft.take       the accepted rows of `fresh` -> the chat's blocks
//   draft.copy       guesses from the text before the answer, if it goes on like that. Runs beside the steps above. draft.grow then adds none
//   draft.start      the next token and masks -> the stream
//   draft.join       before attention
//   draft.attention
//   draft.join       before the feed-forward product
//   draft.feed       or the target's own muse.feed, with the draft's weights. And so on for every layer
//   draft.join       after layer 4: only the output's norm
//   draft.words      the 16 best tokens of each place. The plain way uses muse.table, the raw product (Places::raw): the target's scale and soft limit make
//                    the guesses much worse (3.99 -> 2.56 tokens a step)
//   draft.pairs      a score for each pair of neighbours
//   draft.luck       only if the answer is not greedy: the target's noise, added to these scores
//   draft.grow       the most likely guesses as a tree: the next check's lines
//
// Who adds: as in the target, attention and feed write their plain result to `owed`. The next join runs the layer's second convolution over it, adds it to
// the stream, norms the sum for the coming part, and runs that part's first convolution. So its output `input` is what the large products read.
//
// `rows` of a pass are its places: 16 with an M5's matrix unit, 8 elsewhere, where 16 rows cost nearly twice as much. Every place sees every other one.
// Nothing here can change an answer, only how many guesses are right. So all ways are "fast only" and may be used in exact mode too.
#pragma once
#include "muse.h"

namespace muse_draft {

using core::ROWS, core::CHATS, core::Span;
constexpr int LAYERS = 5, PLACES = 16, WIDTH = muse::WIDTH, INNER = muse::INNER, TOKENS = muse::TOKENS;      // PLACES: the most. There is always room for them
constexpr int HEADS = 32, SHARED = 8, HEAD = 128;       // 4 heads of q use one of k and v
constexpr int TAKEN = 5, TAKEN_LAYERS[TAKEN] = {2, 14, 26, 38, 50};      // layers of the target whose inputs the draft reads (dflash.target_layers in its file)
constexpr int WINDOW = 2048;                            // in every layer, as in the target's windows
constexpr int GROUP = 16, GROUPS = WIDTH/GROUP;         // the convolutions have one pair of factors for 16 columns
constexpr int RANK = 256, BEST = 16;                    // of the scores for pairs
constexpr float EPS = 1e-5f, ROPE = 500000;             // value i of a head is turned together with value i + 64
constexpr int CONTROL = 200000;                         // tokens from here on are no text
constexpr int MASK = 201818;                            // the token of a place that is still open

// What a chat keeps, per token: keys (normed and turned) and values in blocks of muse::BLOCK tokens, as in muse::Keep. A layer's share begins at
// layer*SHARE in each block: keys of head 0 to 7, then values of head 0 to 7, each [BLOCK][HEAD] in FP16. Only accepted tokens are ever written there.
constexpr size_t SHARE = size_t(muse::BLOCK)*HEAD*SHARED*2*2;

struct Places : muse::Places {          // stream, added, owed, input, input16, factor, sums and scores as there, for PLACES rows
    Span taken[TAKEN];      // [ROWS][WIDTH]    FP32. The target's joins write their `added` here
    Span sum;               // [ROWS][WIDTH]    FP32
    Span fresh;             // [LAYERS][2*SHARED][ROWS][HEAD]    FP16, in the order of a block, all chats' rows. Turned for the row's own position
    bool text = false;      // for take: every row is taken (a prompt, one chat at a time). Otherwise `path` of the chat's Record says which ones
    int from = 0;           // for take, with text: these rows begin so many behind the chat's first
    Span path[CHATS];       // for take: [ROWS] uint
    Span history[CHATS];    // for copy: a Copy (copy.metal), then the token of every position. Its tokens are at record + offsetof(Record, tokens)
    Span record[CHATS];
    Span table[CHATS];      // the chats' blocks for the draft: one address for 256 tokens

    // For a pass, which is always that of one chat: buffer 0 is its next Check, `rows` are the places
    int chat = 0;           // whose it is
    Span next;              // Line             the next token. copy and grow write the guesses behind it
    Span mix;               // [2][PLACES][4][GROUPS]    factors of the convolutions, for the part that is owed and the coming one: see `turn`
    int turn = 0;           // the coming part's factors are at `turn`, those of the part before at 1 - turn
    Span ids;               // [PLACES][BEST]   int: the best tokens of each place, the best first. Place 0 is the next token itself and stays unused
    Span unary;             // [PLACES][BEST]   their scores, the raw product
    const core::Way * table_way = nullptr;          // for words: the target's output table, and the way that was chosen for it. Written by muse.table: `scores`
    const muse::Layer * table_layer = nullptr;
    Span pairs;             // [PLACES][BEST][BEST]      score of candidate b at place p behind candidate a of place p - 1. At place 1 all a are equal
    uint32_t cold = 0, seed[2] = {0, 0};            // for luck: as in core::Wish
    int guesses = 0;        // for grow: the chat's rows in the next check, the next token included
    bool soften = false;    // for grow, see grow.metal
    enum { FIRST, MIDDLE, LAST } join = FIRST;      // FIRST: nothing is owed yet. LAST: only the norm follows, without a convolution
    const muse::Layer * before = nullptr;           // for a join: the layer of the part that is owed
};

// The encode function of a way: steps([](Encoder & e, const Layer & l, const Places & p, int rows) { ... })
using Layer = muse::Layer;              // weights by their names in the draft's file. `end` has fc, enc.output_norm, output_norm, selector_*, and the target's token_embd and output
template<class F> core::Way::Encode steps(F f) { return core::steps_for<Layer, Places>(f); }

}  // namespace muse_draft
