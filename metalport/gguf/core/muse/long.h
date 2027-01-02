// Muse's prompts from about 65 tokens on, read by all units of the chip together: the GPU, the Neural Engine and the processor's matrix unit share the rows
// of the feed-forward products. Fast mode only. muse.mm gives it the loaded layers and the chat's blocks.
//
// A prompt goes through the layers in pieces of up to 1,024 tokens, one step for each piece and layer. So that the other units always have work while the
// GPU does something else, a piece's feed-forward part is spread over later steps. In step i, with piece k and layer l:
//     close      the last product of piece k in layer l - 1 is ready: its part of the stream
//     middle     the first two products of step i - late are ready: SwiGLU, and the last product is given
//     attention  of piece k in layer l
//     open       the first two products of piece k are given
#pragma once
#include "../engine.h"
#include "../lanes.h"
#include "../muse.h"
#include "../round.h"
#include "../units.h"
#include <atomic>
#include <cstdlib>
#include <exception>
#include <thread>

namespace core { struct Model; }

namespace muse {

// How the rows of the two kinds of products are divided: the feed-forward gate and input (19,968 rows each), and the last one (6,656). The GPU has the rest.
struct Split {
    std::string models;                 // folder of the Core ML models. Empty: without the Neural Engine
    int up = 3840, down = 1536;         // rows of the processor's matrix unit, multiples of 32. Taken as 0 on chips without one
    int late = -1;                      // steps between open and middle. -1: two from three pieces on, one for two, none for one
};

// Where a chat keeps its keys and values.
struct Store {
    std::function<Keep(int layer)> keep;
    std::vector<id<MTLResource>> blocks;    // what the tables' addresses lie in
    int stored = 0;                         // tokens in it. The prompt goes behind them
    std::map<int, Span> taken;              // for a draft: layer -> [tokens from `from` on][WIDTH] FP32, the stream before its attention
    int from = 0;
    std::function<bool()> stop;             // asked before each step: true if nobody wants the prompt any more
};

// What round_blank writes behind a chat's rows: one entry for the layers that see everything and one for those with a window. layer: the first of its kind
struct Zeros { int layer, layers, stretches; core::Blank how; };
inline const Zeros blanks[2] = {
    {0, LAYERS - LAYERS/4, 2*SHARED, {uint32_t(core::BLOCK), HEAD*2, uint32_t(SHARE), TOGETHER, core::BLANK_BEHIND, 0}},
    {3, LAYERS/4, 2*SHARED, {uint32_t(core::BLOCK), HEAD*2, uint32_t(SHARE), TOGETHER, core::BLANK_BEHIND, 0}}};

struct Long {
    // start: the embedding, end: the output's norm and table. They have to outlive this.
    Long(core::Engine & engine, const muse::Layer & start, const muse::Layer * layers, int count, const muse::Layer & end, const Split & split);
    ~Long();
    Long(const Long &) = delete;
    // The models of the Neural Engine load in the background. loaded() never waits. Before that read() waits, and the GPU alone reads sooner. Also true if they are broken: settle() and read() say so.
    bool loaded() const { return done; }
    bool works() const { return done && !broken && rest.over(); }
    void settle();              // waits for them
    // A tiny product for the Neural Engine and one for the processor, so that both are awake when a prompt needs them. Never waits. For trials: nothing calls it yet
    void wake();
    static bool fits(const muse::Layer & layer, const muse::Layer & end);       // the large weights have an order that the kernels can read
    // Reads n tokens. Returns the scores of the last `rows` of them, at most 16. Null: stopped, and nothing is under way any more. Also null if the Neural
    // Engine failed twice at a product: then works() is false for ten minutes, so the GPU reads these tokens, which don't count, and all others alone. After that the Neural Engine gets another try.
    const float * read(const Store & store, const int32_t * ids, int n, int rows);

    std::function<void(int layer, int piece, const float * stream, int first, int n)> watch;    // for tests: the stream after each layer. Everything is then waited for
    // for tests: what the steps of a layer leave, [count] FP32 or FP16. Everything is then waited for
    std::function<void(const char * name, int layer, const void * values, size_t count, bool half)> peek;
    bool narrow = getenv("CORE_LONG_LISTS") && atoi(getenv("CORE_LONG_LISTS"));       // for trials: up and gate too pick their large columns anew for every 128 tokens. Not for a chip with a matrix unit, which has no kernel for it
    int by = 16;                // the processor takes tokens by so many. 64: for trials, as before
    bool by_hand = getenv("CORE_LONG_HAND") && atoi(getenv("CORE_LONG_HAND"));        // for comparisons: a chip with a matrix unit looks over the stored tokens without it, as before
    int look_rows = getenv("CORE_LONG_LOOK") ? atoi(getenv("CORE_LONG_LOOK")) : 64;       // tokens that look over the stored ones at once with the matrix unit. 0: a whole piece
    // From so many tokens in the chat on, the prompt's own counted, it does so. Up to 1,024 it gained nothing on the M5: 768 tokens +0.1%, 1,024 +1.5%, but 2,048 -5.1% and 3,929 -10.7% (in turns)
    int look_from = getenv("CORE_LONG_LOOK_FROM") ? atoi(getenv("CORE_LONG_LOOK_FROM")) : 1025;
    bool all_last = getenv("CORE_LONG_LAST") && atoi(getenv("CORE_LONG_LAST"));      // for comparisons: the last layer calculates all tokens, as before, also those whose scores nobody wants
    std::vector<int> cuts;      // for trials: the pieces of a prompt with just so many tokens. Multiples of 64 but for the last, at most PART
    std::vector<int> asked;             // for tests: tokens whose scores are wanted too. They come in `answers` [asked][TOKENS]
    Span answers;
    bool trace = false, trace_pieces = false;       // trace_pieces: with "PIECE w|" or "PIECE a|" before the name, for layers with a window and those that see all tokens
    std::map<std::string, std::pair<double, int>> steps;
    double total = 0, chip = 0, neural_time = 0, cores_time = 0;         // seconds of the last prompt, and how long each unit worked
    int neural_products = 0, repeated = 0, replaced = 0;    // repeated: failed at first, replaced: failed twice and were done by the processor
    bool again = false;         // for tests: the processor replaces a product that failed twice, which is slow, and the prompt goes on
    std::function<bool(int product, int attempt, const core::Shared & y)> spoil;       // for tests: true lets this attempt fail
    std::vector<core::Lane::Time> graphics_times;                       // of the last prompt's submissions. Those of the others: neural.times, cores.times
private:
    struct Weight { Span data, scales; int K = 0, M = 0; bool rows32 = false; };        // rows32: in this order, else q4.tiles16
    struct Parts { Weight q, k, v, gate, out, feed_gate, feed_up, feed_down; Span attn_norm, attn_post, q_norm, k_norm, feed_norm, feed_post; bool window; };
    struct Piece { int first, n; Span stream, owed; int at = 0; };      // at: its number in the prompt
    // One size of a product on the Neural Engine, and the rows that each unit has with it.
    struct Size { core::Neural model; int N = 0, neural = 0, graphics = 0; };
    struct Kind {                       // 0: gate and up, 1: down
        int K, M, most, cores = 0, whole = 0, widest = 0, graphics = 0;     // whole: lines of weights the models take. widest: most rows of the Neural Engine, graphics: most of the GPU
        std::vector<Size> sizes;        // from small to large
    };
    // A layer's INT8 weights for the Neural Engine and the processor. The GPU reads its rows as they are loaded.
    // With a matrix unit in the GPU the processor makes them, two layers' memory in turns: last is the Neural Engine's newest job with them, ready the processor's job that makes them.
    struct Rows { core::Shared lines; Span panels; uint64_t last = 0, ready = 0; };
    struct Sums { std::map<int, core::Shared> neural; Span cores, apart_neural, apart_cores, graphics; };
    struct Inputs { Span panels, sizes, classes, bits, list, large, steps; };      // of INT8 products: see long.metal
    struct Slot : Inputs {              // a product under way, from its inputs to its sums
        std::map<int, core::Shared> codes;   // by the model's tokens
        Sums sums[2];
        Span wide, shares;              // of the first two: SwiGLU, the inputs of the last product [token][INNER] in FP16, and the sum of each 16 of them
        const Size * size = nullptr;
        int n = 0;
        uint64_t neural = 0, cores = 0;
    };
    Weight weight(const core::Tensor & t);
    Span room_for(size_t bytes) { return {engine.room(bytes), 0}; }
    void product(core::Passes & p, const char * name, const char * kernel, const Weight & w, Span x, Span factor, Span sums, int n, Span out, int bytes);       // on the GPU without a matrix unit: the whole weight
    int batch() const;            // tokens that look over the stored ones at once with the matrix unit
    int group(int K) const;       // tokens that have one list of large columns
    void ready_inputs(core::Passes & p, int K, int most, Inputs & to, Span x, Span codes, int n, bool panels, Span sizes = {});
    // INT8 on the GPU's matrix unit: the first rows of a weight, with inputs from ready_inputs. The kernel picks the large columns' weights itself.
    void columns(core::Passes & p, const Weight & w, const Inputs & in, int most, int n, int rows, int from, Span & apart, const char * whose = "large columns");
    void unit_product(core::Passes & p, const char * name, const Weight & w, const Inputs & in, int most, Span codes, int rows, int n, Span out, int pitch, bool halves = false);
    // What the chips with a matrix unit do differently. M5, 1,024 tokens, in turns: ahead 2.12 -> 1.99 s (with a warm chip 2.13 -> 2.08), halves 15 ms less work for the GPU. wide, the widest
    // model for down too, makes the Neural Engine the limit: 2.12 -> 2.22 s. CORE_LONG_M5=ahead,wide,halves tries others
    struct { bool ahead = true, wide = false, halves = true; } m5;
    void prepare(const Kind & kind, const Weight & w, Rows & to, const char * name);
    void ready_rows(core::Passes & p, const Kind & kind, const Weight & w, Rows & to);
    void give(core::Passes & p, Kind & kind, Slot & slot, Span inputs, int n, int piece, std::initializer_list<std::pair<const Weight *, Rows *>> products);
    void take(core::Passes & p, const Slot & slot);
    void attention(core::Passes & p, int number, Piece & piece, const Keep & keep, bool stored_only = false);       // stored_only: ends when keys and values are stored
    void show(core::Passes & p, const char * name, int layer, Span values, size_t count, bool half);

    core::Engine & engine;
    std::vector<Parts> layers;
    Weight output;
    Span table, output_norm;
    int late;                           // Split's
    Kind kinds[2];
    Rows rows[2][3];                    // for even and odd layers: up, gate, down
    std::vector<Slot> opened, closing;  // first two products under way, and last ones
    std::vector<Piece> pieces;
    void build();
    void load(const std::string & models);
    std::thread loader;
    std::atomic<bool> done{false}, failed{false};       // failed: twice at a product of this prompt
    core::Rest rest;
    std::exception_ptr broken;
    Span looks_checks;          // the Check of each batch of tokens that looks over the stored ones [piece][PART]
    Span checks, scores, text, text_sizes, factor, sums, q, k, v, gate, seen, ends, mid, mid_factor, mid_sums;
    int under_way = 1;                  // pieces at once
    bool unit;                          // the GPU has a matrix unit: its own products are INT8 too
    bool unit_looks = false;            // and this prompt looks over the stored tokens with it
    Inputs look, answer;                // of the attention's products
    Span look_codes, answer_codes;
    core::Shared wake_codes, wake_sums;
public:
    core::Lane neural, cores;           // the last members: their jobs use the others
};

Long * long_of(core::Model & model);     // for tests: nullptr if the model has none

}  // namespace muse
