// Muse's prompts from about 65 tokens on, read by all units of the chip together. Fast mode only. The first version: the GPU alone, one long
// stretch for keys and values, weights in the order "row". Nothing here is registered as a way of a part, as pieces of a prompt overlap.
#pragma once
#include "../engine.h"
#include "../lanes.h"
#include "../muse.h"

namespace muse {

struct Long {
    Long(core::Engine & engine, const std::string & path, int layers, int room);
    // Reads n tokens from position 0 on. Returns the scores of the last `rows` of them, at most 16.
    const float * read(const int32_t * ids, int n, int rows);

    std::function<void(int layer, int piece, const float * stream, int first, int n)> watch;    // for tests: the stream after each layer. Every layer is then waited for
    bool trace = false;
    std::map<std::string, std::pair<double, int>> steps;
    double total = 0, chip = 0;         // seconds of the last prompt, and how long the GPU worked
private:
    struct Weight { Span data; int K = 0, M = 0; };
    struct Layer { Weight q, k, v, gate, out, feed_gate, feed_up, feed_down; Span attn_norm, attn_post, q_norm, k_norm, feed_norm, feed_post, store; };
    struct Piece { int first, n; Span stream, owed; };
    Weight load(const std::string & name);
    Span plain(const std::string & name);
    Span room_for(size_t bytes);
    void unpack(core::Passes & p, const Weight & w, Span to, int from, int rows);
    void product(core::Passes & p, const char * name, const Weight & w, Span tiles, Span x, int n, Span out);
    void weights(core::Passes & p, const Layer & l);
    void layer(core::Passes & p, int number, Piece & piece);

    core::Engine & engine;
    core::File file;
    std::vector<Layer> layers;
    Weight table, output;
    Span output_norm;
    int room;                           // most tokens
    std::vector<Piece> pieces;
    Span scores, tiles, q, k, v, gate, queries, seen, up, feed_gate, wide, half_q, half_k, half_v, half_gate, half_out, half_feed_gate, half_up, half_down;
};

}  // namespace muse
