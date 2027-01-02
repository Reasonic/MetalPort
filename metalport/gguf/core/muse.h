// Muse Glimmer 1.5 30B: its sizes, places, and what a chat keeps. 52 equal layers, all large weights Q4_K.
//
// A check, part by part:
//   muse.embed      the rows' tokens, from `lines`: the normed embedding in `stream`, 0 in `owed`
//   muse.join       before attention
//   muse.attention  of layer 0
//   muse.join       before the feed-forward product
//   muse.feed       of layer 0, and so on for every layer
//   muse.join       after layer 51, with the output's norm
//   muse.table      the output product and the soft limit
//
// Who adds: attention and feed never touch the stream. They write the plain result of their last product to `owed`. The next join norms it (RMS
// over the row, epsilon POST, times `post`), adds it to the stream, and norms the sum for the coming part (epsilon PRE, times `norm`).
// As nothing is owed at the start, the first join is no special case.
#pragma once
#include "core.h"

namespace muse {

using core::ROWS, core::CHATS, core::BLOCK, core::Span;
constexpr int LAYERS = 52, WIDTH = 6656, INNER = 19968, HEADS = 32, SHARED = 2, HEAD = 128, TOKENS = 202048;      // HEADS of q, SHARED of k and v: 16 heads of q use one
constexpr int WINDOW = 2048;                    // in three of four layers a token sees itself and the 2,047 before it
constexpr float PRE = 1e-5f, POST = 1e-8f;      // epsilon of the norms before a part (also q and k) and after it
constexpr float ROPE = 500000;                  // only in layers with a window: all 128 values of a head of q and k are turned, in pairs of neighbours
                                                // (0 1, 2 3, ...). The layers that see everything know no positions
constexpr float SCALE = 0.1961161345243454f, CAP = 20;          // scores = CAP*tanh(SCALE*product/CAP)

// What a chat keeps of a layer: keys (normed, and turned in layers with a window) and values, in blocks of BLOCK tokens that can lie anywhere. `table` has one address for
// each block: token t is in block t / BLOCK at place t % BLOCK. In a layer with a window, blocks that no row can see any more have address 0.
// In the kernel:  struct Block { device half * at; };  device const Block * table [[buffer(3)]];
// A layer's share begins `at` bytes into each block: keys of head 0, keys of head 1, values of head 0, values of head 1, each [BLOCK][HEAD] in FP16.
// Rows that were taken back are overwritten by the chat's next check.
constexpr size_t SHARE = size_t(BLOCK)*HEAD*SHARED*2*2;
struct Keep { Span table; uint32_t at = 0; };
constexpr int TOGETHER = 32;                    // tokens that attention takes at once, seen or not. So of the last ones nobody has written the rest gets zeros: round_blank

// Values that go from part to part. FP32 unless it says so.
struct Places : core::Places {
    Span stream;            // [ROWS][WIDTH]    without what is still owed
    Span added;             // [ROWS][WIDTH]    a join writes the new stream here and leaves the old one. In the layers whose input the draft reads,
                            //                  this is the draft's own place
    Span owed;              // [ROWS][WIDTH]    the last part's output, before its norm
    Span input;             // [ROWS][WIDTH]    the normed input of the coming part
    Span input16;           // [ROWS][WIDTH]    FP16: input = input16*factor[row]. Its buffer is nil if the coming part does not ask for it, then a join writes none of the three
    Span factor;            // [ROWS]           a power of two for each row. A join may always write 1
    Span sums;              // [ROWS][WIDTH/256] the sum of each 256 values of input16. Written together with it
    Span post, norm;        // [WIDTH]          for a join: weights of the norm after the part that is owed, and before the coming one
    Span scores;            // [ROWS][TOKENS]   only for table
    bool raw = false;       // for table: scores are the plain product, without SCALE and limit. The draft needs them so
    Keep keep[CHATS];       // for attention: this layer's keys and values of guest i
    bool second = false;    // for a join: false before attention, true before feed
};

struct Layer : core::Layer {
    bool window = false;    // a token sees only the last WINDOW tokens, and q and k are turned by their position. In layers 3, 7, ... 51 neither
};

// The encode function of a way: steps([](Encoder & e, const Layer & l, const Places & p, int rows) { ... })
template<class F> core::Way::Encode steps(F f) { return core::steps_for<Layer, Places>(f); }

}  // namespace muse
