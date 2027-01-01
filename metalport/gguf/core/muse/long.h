// Muse's prompts from about 65 tokens on, read by all units of the chip together: the GPU, the Neural Engine and the processor's matrix unit share the rows
// of the feed-forward products. Fast mode only. Still to come: blocks for keys and values in place of one long stretch, the M5's GPU steps.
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
#include "../units.h"

namespace muse {

// How the rows of the two kinds of products are divided: the feed-forward gate and input (19,968 rows each), and the last one (6,656). The GPU has the rest.
struct Split {
    std::string models;                 // folder of the Core ML models. Empty: without the Neural Engine
    int up = 3840, down = 1536;         // rows of the processor's matrix unit, multiples of 32. Taken as 0 on chips without one
    int late = -1;                      // steps between open and middle. -1: two from three pieces on, one for two, none for one
};

struct Long {
    Long(core::Engine & engine, const std::string & path, int layers, int room, const Split & split);
    // Reads n tokens from position 0 on. Returns the scores of the last `rows` of them, at most 16.
    const float * read(const int32_t * ids, int n, int rows);

    std::function<void(int layer, int piece, const float * stream, int first, int n)> watch;    // for tests: the stream after each layer. Everything is then waited for
    bool trace = false;
    std::map<std::string, std::pair<double, int>> steps;
    double total = 0, chip = 0, neural_time = 0, cores_time = 0;         // seconds of the last prompt, and how long each unit worked
    int neural_products = 0;
private:
    struct Weight { Span data, scales; int K = 0, M = 0; };
    struct Layer { Weight q, k, v, gate, out, feed_gate, feed_up, feed_down; Span attn_norm, attn_post, q_norm, k_norm, feed_norm, feed_post, store; };
    struct Piece { int first, n; Span stream, owed; };
    // One size of a product on the Neural Engine, and the rows that each unit has with it.
    struct Size { core::Neural model; int N = 0, neural = 0, graphics = 0; };
    struct Kind {                       // 0: gate and up, 1: down
        int K, M, most, cores = 0, whole = 0, widest = 0, graphics = 0;     // whole: lines of weights the models take. widest: most rows of the Neural Engine, graphics: most of the GPU
        std::vector<Size> sizes;        // from small to large
        bool one() const { return K <= 8192; }       // one list of large columns for all tokens
    };
    struct Rows { core::Shared lines; Span panels, half; };     // a layer's INT8 weights for the Neural Engine and the processor, FP16 tiles for the GPU
    struct Sums { std::map<int, core::Shared> neural; Span cores, apart_neural, apart_cores, graphics; };
    struct Slot {                       // a product under way, from its inputs to its sums
        std::map<int, core::Shared> codes;   // by the model's tokens
        Span panels, sizes, classes, bits, list, large, steps;
        Sums sums[2];
        const Size * size = nullptr;
        int n = 0;
        uint64_t neural = 0, cores = 0;
    };
    Weight load(const std::string & name, const char * order = "q4.tiles16");
    Span plain(const std::string & name);
    Span room_for(size_t bytes);
    void product(core::Passes & p, const char * name, int K, int rows, Span half, Span x, int n, Span out, int pitch);
    void ready_rows(core::Passes & p, const Kind & kind, const Weight & w, Rows & to);
    void give(core::Passes & p, Kind & kind, Slot & slot, Span inputs, int n, std::initializer_list<std::pair<const Weight *, Rows *>> products);
    void take(core::Passes & p, const Slot & slot);
    void attention(core::Passes & p, int number, Piece & piece);

    core::Engine & engine;
    core::File file;
    std::vector<Layer> layers;
    Weight table, output;
    Span output_norm;
    int room, late;                     // most tokens, and Split's late
    Kind kinds[2];
    Rows rows[2][3];                    // for even and odd layers: up, gate, down
    std::vector<Slot> opened, closing;  // first two products under way, and last ones
    std::vector<Piece> pieces;
    Span scores, tiles, q, k, v, gate, queries, seen, wide, half_q, half_k, half_v, half_gate, half_out;
    std::atomic<int> failed{0};
    core::Lane neural, cores;           // the last members: their jobs use the others
};

}  // namespace muse
