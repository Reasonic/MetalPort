// Qwen4 on the engine: loading, choosing the ways, and one check after another.
#pragma once
#include "engine.h"
#include "qwen4.h"

namespace core {

struct Times { double total = 0, sent = 0, chip = 0; int steps = 0, waits = 0; };       // ms

struct Qwen4 {
    Engine & engine;
    File file;
    bool exact;
    std::vector<Layer> layers;
    Layer end;                                      // final mix and output table, by their names in the file
    Places first;                                   // where a check starts. The swaps of a check are made on a copy
    int room = 0;                                   // tokens there is place for
    int turn = 0, stored = 0, kept = 0;             // what the last whole check left: its place, tokens that count, its open rows that count
    Times times;
    std::function<void(const char * part, int layer, const Places &)> watch;     // after each part, for tests. The check then runs in pieces

    Qwen4(Engine & engine, const std::string & path, int room, bool exact);
    const float * check(const int32_t * tokens, int rows, bool open);           // scores [rows][TOKENS], valid until the next check
    const float * repeat(const int32_t * tokens, int rows, bool open);          // calculates the same again without counting it
    void take_back(int rows);                       // the last rows of the last check do not count
    void forget();
    void list() const;                              // prints the chosen ways
    size_t resident = 0;

private:
    enum { MIX, DELTA, ATTENTION, EXPERT, NGRAM, LAST, PARTS };
    std::vector<const Way *> chosen[PARTS];         // [layer*(ROWS + 1) + rows]
    id<MTLBuffer> checks = nil;
    int cached = -1;                                // the file again, for rows of the embedding
    void choose(int part, Layer & layer, size_t at);
    void load(Layer & layer);
    void embed(int32_t token, float * to) const;
    void run(const int32_t * tokens, int rows, bool open);
    const Way & way(int part, size_t layer, int rows) const;
};

}  // namespace core
