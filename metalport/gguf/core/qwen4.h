// Qwen4-35B-A3B: its sizes, places, and what a chat keeps. 40 layers in groups of four: three with a delta net, one with attention.
//
// A check, part by part:
//   qwen4.embed      the rows' tokens, from `lines`: the embedding in `owed`, streams and amounts 0
//   qwen4.mix        before the block
//   qwen4.delta      or qwen4.attention, in layers 3, 7, ... 39
//   qwen4.mix        before the experts
//   qwen4.experts    and so on for every layer
//   qwen4.ngram      once, before the first mix of layer 1
//   qwen4.last       a mix without amounts
//   qwen4.table      the output table. The draft uses it too
//
// Who adds: a block (delta, attention, experts) never touches the streams. It writes its output to `owed`. The next mix, or `last`, adds it to
// each stream, times 2*sigmoid(amount). As 2*sigmoid(0) is 1, the first mix is no special case. Only ngram differs: it adds what is owed and its
// own output to the streams, and leaves `owed` at 0.
#pragma once
#include "core.h"

namespace qwen4 {

using core::ROWS, core::CHATS, core::BLOCK, core::Span;
constexpr int LAYERS = 40, WIDTH = 2048, STREAMS = 4, LOW = 256;        // LOW: outputs of a mix's first product
constexpr int KEYS = 16, VALUES = 32, HEAD = 128, CHANNELS = HEAD*(2*KEYS + VALUES), WINDOW = 3;       // delta net: heads, and the rows its convolution looks back
constexpr int QUERIES = 16, SHARED = 2, WIDE = 256;                     // attention: heads of q, heads of k and v, their size
constexpr int SCOUTS = 4, FOUR = 4, TOP = 512;                          // choice of tokens: heads of its query, each HEAD wide, tokens of a group, groups that a row may take
constexpr int EXPERTS = 256, CHOSEN = 8, INNER = 512, TOKENS = 248320;
constexpr int GRAMS = 9, HASHES = 16;                                   // ngram: the rows its convolution looks back (the 3rd, 6th and 9th before a row), rows of the large table for a token
constexpr float EPS = 1e-6f, ROPE = 1e7f;                               // of every norm. ROPE: only the first 64 values of a head are turned, value i with value i + 32

// Values that go from part to part. FP32 unless it says so. There is room for ROWS rows, or for Model::most if a longer piece of a prompt goes through at once. Then a part has one chat, a chain of rows with open = 0,
// and four times the scratch. A piece never writes behind row ROWS of `window`, `keys`, `values`, `gates` and `grams` of a chat: its own rows stay in the scratch, and only the state and the front of
// `window` and `grams` change. A way for up to ROWS rows also gets longer pieces, in sets (Model::in_sets)
struct Keep;
struct Places : core::Places {
    Span streams;           // [ROWS][STREAMS][WIDTH]  without what is still owed
    Span added;             // [ROWS][STREAMS][WIDTH]  a mix (and ngram) writes the new streams here and leaves the old ones, then the engine swaps them
    Span owed;              // [ROWS][WIDTH]           the last block's output
    Span amount;            // [ROWS][STREAMS]         its weight for each stream, before 2*sigmoid
    Span next;              // [ROWS][STREAMS]         the same for the coming block: a mix reads `amount` and writes `next`, then the engine swaps them
    Span input;             // [ROWS][WIDTH]           the mixed input of the coming block, or of the output table. Before delta or attention of the layers that the draft reads, this is the draft's own place
    bool input32 = true;    // for a mix of more than ROWS rows: does anybody read `input`? If not, it only writes input16. Up to ROWS rows it always writes both
    Span input16;           // [ROWS][WIDTH]           the same in FP16. Its buffer is nil if the coming block does not ask for it, then a mix does not write it
    Span scores;            // [ROWS][TOKENS]          only for table
    int words = TOKENS;     // for table: only the first so many, a multiple of 32. Two rows of scores are always TOKENS apart
    Span grams;             // [ROWS][HASHES][128]     only for ngram: each token's rows of the large table. They come from the processor, see Grams
    Span chosen;            // [ROWS][CHOSEN]   int    only for experts: which ones a row takes
    const Keep * keep = nullptr;                    // [chats] for delta, attention and ngram: what guest i keeps of this layer
    Span products;          // for a piece of more than ROWS rows: the block's largest product, if somebody else has calculated it (neural.h), else nil. Delta: [ROWS][CHANNELS + VALUES*HEAD], its input. Attention: its q, at the scratch memory's start
    bool second = false;    // for a mix: false before delta or attention (hc_attn_*), true before the experts (hc_ffn_*)
};

// What a chat keeps of a layer.
//
// States with two places (delta net, ngram): `turn` is the guest's Check.turn, which a kernel that gets both places doesn't need to read: the encode
// function knows Guest::turn. A check reads place 1 - turn and writes place turn, so it can be repeated. The check before left its `kept` accepted rows
// as the first ones of its place, whatever its tree was (Model::gather moves them there): so the rows before this check are
// window[1 - turn], rows kept to kept + WINDOW - 1. `kept` is read from Check in the kernel.
//   open = 1 (guesses): this check's rows stay out of the state. state[turn] = state[1 - turn] with the `kept` rows of 1 - turn added, no more
//   open = 0 (a prompt): they go into it, and the next check comes with kept = 0. So the part also copies its last WINDOW rows (GRAMS in ngram) to the
//   front of window[turn]
// A step that writes a place belongs to one chat (Encoder::chat), because the gate leaves out the steps of a chat whose answer is over. A step for all chats at once has to
// skip those with rows = 0 itself, or kept rows would go into the state twice.
//
// Guesses are a tree: a row's older rows are those on its path, then those before the check. qwen4_path.metalh has `older` for that. Guest::tree is false
// if the rows are surely a chain. Rows that aren't on a row's path may not change a bit of its result.
//
// Attention: keys and values lie in blocks of BLOCK tokens that can be anywhere. `table` has one address for each block: token t is in block t / BLOCK at
// place t % BLOCK. In the kernel:  struct Block { device uchar * at; };  device const Block * table [[buffer(n)]];
// A layer's share begins `at` bytes into each block:
//   keys    FP16 [BLOCK][SHARED][WIDE]      normed and turned by the position
//   values  FP16 [BLOCK][SHARED][WIDE]
//   index   FP16 [BLOCK][HEAD]              keys for choosing groups, as indexer.k_proj gives them
//   groups  FP16 [BLOCK/FOUR][HEAD]         for each FOUR tokens the mean of their index keys, normed (indexer.k_norm), turned by the first one's position
// A check's rows go to place stored + row. Those of wrong guesses are overwritten later.
// Group g is complete if token 4g + 3 is there. Every check first makes the groups (stored - kept)/FOUR to stored/FOUR - 1 from `index`, and a prompt (open = 0) also those
// that its own rows complete. Groups that guesses complete lie in scratch: one for each row at a position 4g + 3, from itself and the 3 before it on its path.
// A row sees: the TOP best complete groups of its path (its own included if it completes one), by the sum over the SCOUTS heads of max(0, query*group), and the 1 to 3 tokens behind the
// last complete group. With up to TOP groups that is everything, and no choice is needed.
struct Keep {
    Span state[2];          // [VALUES][HEAD][HEAD]                delta net: S[value][key], the outputs are S*q/sqrt(HEAD)
    Span window[2];         // [WINDOW + ROWS][CHANNELS]           3 rows before the check, then the check's rows, before the convolution
    Span keys[2];           // [ROWS][KEYS][HEAD]                  the check's rows, ready for the state
    Span values[2];         // [ROWS][VALUES][HEAD]
    Span gates[2];          // [2][ROWS][VALUES]                   decay (as it multiplies the state), then beta
    Span table; uint32_t at = 0;            // attention
    Span grams[2];          // [GRAMS + ROWS][STREAMS*WIDTH]       ngram: 9 rows before the check, then the check's rows, before the convolution
};
// Steps that belong to one chat: f(what it keeps, guest, its lines), with buffer 0 and `rows` of that chat
template<class F> void each(core::Encoder & e, const Places & p, F f) {
    for (int i = 0; i < p.chats; ++i) { e.chat(i); f(p.keep[i], p.guests[i], p.lines + size_t(p.guests[i].row)*sizeof(core::Line)); }
    e.chat(-1);
}
constexpr size_t KEYS_AT = 0, VALUES_AT = size_t(BLOCK)*SHARED*WIDE*2, INDEX_AT = 2*VALUES_AT, GROUPS_AT = INDEX_AT + size_t(BLOCK)*HEAD*2, SHARE = GROUPS_AT + size_t(BLOCK/FOUR)*HEAD*2;

struct Layer : core::Layer {
    bool attention = false, grams = false;          // grams: the n-gram embeddings are added before its first mix
};

// The encode function of a way: steps([](Encoder & e, const Layer & l, const Places & p, int rows) { ... })
template<class F> core::Way::Encode steps(F f) { return core::steps_for<Layer, Places>(f); }
void plain_delta(core::Encoder & e, const Layer & l, const Places & p, int rows);      // the plain delta net, for the checks that a faster way can't do

}  // namespace qwen4
