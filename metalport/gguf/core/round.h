// Choosing tokens on the chip, see round.metal. Nothing here knows a model.
#pragma once
#include "engine.h"
#include "round.metal"

namespace core {

// temperature 0: always the best token. top_k 0, top_p 1 and min_p 0 are off. The order is llama.cpp's: top_k, top_p, min_p, and then the temperature.
Wish wish(int words, double temperature, int top_k, double top_p, double min_p, uint64_t seed, const std::vector<int> & ends);

// The tokens that the filters leave, best first. Empty: a score is no number
struct Allowed { uint token, gap, far; };       // gap: behind the best score, far: the same after the temperature, see round_numbers.metalh
std::vector<Allowed> allowed(const float * scores, const Wish & wish);

// The chip's choice on the processor: for the first token of an answer, and for the tests. The same as drawing among allowed(), but quick. -1: a score is no number.
// place: position of the new token in the text
int choose(const float * scores, const Wish & wish, uint32_t place);

// Zeros where attention multiplies rows that nobody has written, see Blank. For the chat whose Check is in buffer 0 (Encoder::chat) and one of its tables, whose layers begin each block with layer 0. Any step of the same submission
// that writes or reads these rows has to wait for it. CORE_FAULT=blank leaves it out, and CORE_FAULT=front that in front: for the tests
void blank(Encoder & e, Span table, int layers, int stretches, const Blank & how);

// Work places for all rows of a check, whoever's they are.
struct Chooser {
    Span picks, cuts, bins;
    Chooser(Engine & engine, int words);
    void clean();                                       // after a check that failed
    // For the chat whose Check is in buffer 0 (Encoder::chat), with its own wish and chain. w: what the wish holds. scores [ROWS][words] and lines [ROWS] of
    // the whole check. Leaves the record, the chat's next Check and the first of its next lines. The caller waits before and after.
    void encode(Encoder & e, const Wish & w, int rows, Span scores, Span lines, Span wish, Span chain, Span record, Span next, Span next_lines) const;
};

}  // namespace core
