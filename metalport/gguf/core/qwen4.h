// Qwen4's sizes, places and states for the engine in core.h.
//
// A layer is four parts in this order: mix, delta or attention, mix, experts. Before the mix of layer 1: ngram. After the last layer: last
// (a mix without amounts, then the output table).
//
// Who adds: a block (delta, attention, experts) never touches the streams. It writes its output to `owed`. The next mix, or `last`, adds it.
// A check starts with streams 0, `owed` the embedding and amounts 0, as 2*sigmoid(0) is 1, so the first mix is no special case.
// Only ngram differs: it adds what is owed and its own output to the streams, and leaves `owed` at 0.
#pragma once
#include "core.h"

namespace core {

constexpr int ROWS = 16, WIDTH = 2048, STREAMS = 4, LOW = 256;          // rows of a check there is room for; LOW: outputs of a mix's first product
constexpr int KEYS = 16, VALUES = 32, HEAD = 128, CHANNELS = HEAD*(2*KEYS + VALUES), WINDOW = 3;       // delta net: heads, and the rows its convolution looks back
constexpr int QUERIES = 16, SHARED = 2, WIDE = 256, BLOCK = 4;          // attention: heads of q, heads of k and v, their size, tokens of a block
constexpr int EXPERTS = 256, CHOSEN = 8, INNER = 512, GRAMS = 9, TOKENS = 248320;

// Values that go from part to part. FP32 unless it says so.
struct Places {
    Span streams;           // [ROWS][STREAMS][WIDTH]  without what is still owed
    Span added;             // [ROWS][STREAMS][WIDTH]  a mix (and ngram) writes the new streams here and leaves the old ones, then the engine swaps them
    Span owed;              // [ROWS][WIDTH]           the last block's output
    Span amount;            // [ROWS][STREAMS]         its weight for each stream, before 2*sigmoid
    Span next;              // [ROWS][STREAMS]         the same for the coming block: a mix reads `amount` and writes `next`, then the engine swaps them
    Span input;             // [ROWS][WIDTH]           the mixed input of the coming block. In the layers that the draft reads, this is the draft's own place
    Span input16;           // [ROWS][WIDTH]           the same in FP16. Its buffer is nil if the coming block does not ask for it, then a mix does not write it
    Span scores;            // [ROWS][TOKENS]          only for last
    Span scratch;           // SCRATCH bytes for the part alone. Its content is lost when the part ends
    static constexpr size_t SCRATCH = 16 << 20;
    int tokens = 0;         // stored tokens and this check's rows together, at most. The exact number is in Check, as the chip may choose it
    int turn = 0;           // the same as in Check: this check writes to place `turn` of Keep and reads place 1 - turn
    bool second = false;    // for a mix: false before delta or attention (hc_attn_*), true before the experts (hc_ffn_*)
};

// What a layer keeps from check to check. The `kept` open rows are the first ones in place 1 - turn, and the rows before this check are then
// rows kept to kept + WINDOW - 1 of window[1 - turn]. After a prompt (open = 0) the next check comes with kept = 0, so a part that puts its
// rows into the state also copies its last WINDOW rows (GRAMS in layer 1) to the front of window[turn].
struct Keep {
    // delta net
    Span state[2];          // [VALUES][HEAD][HEAD]                read from 1 - turn, add the `kept` open rows, store in turn. Then the check's rows
    Span window[2];         // [WINDOW + ROWS][CHANNELS]           3 rows before the check, then the check's rows, before the convolution
    Span keys[2];           // [ROWS][KEYS][HEAD]                  open rows, ready for the state
    Span values[2];         // [ROWS][VALUES][HEAD]
    Span gates[2];          // [2][ROWS][VALUES]                   decay, then beta
    // attention. Rows that were not accepted are overwritten by the next check
    Span k, v;              // FP16 [tokens][SHARED][WIDE]
    Span index;             // FP16 [tokens][HEAD]                 keys for choosing blocks, as the product gives them
    Span blocks;            // FP16 [tokens/BLOCK][HEAD]           their mean per block, normed and turned. Made again from block stored/BLOCK on
    // layer 1 only, the convolution after the n-gram embeddings
    Span grams[2];          // [GRAMS + ROWS][STREAMS*WIDTH]       9 rows before the check, then the check's rows
};

struct Layer {
    int number = 0; bool attention = false;
    std::map<std::string, Tensor> weights;      // by the name in the file without "blk.N." and ".weight": "ssm_out", "attn_qkv_gate"
    Keep keep;
    const Tensor & operator[](const char * name) const { return weights.at(name); }
};

}  // namespace core
