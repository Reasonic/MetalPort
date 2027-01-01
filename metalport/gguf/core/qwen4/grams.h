// The large table of Qwen4's n-gram embeddings, 11.5 GB. It stays in the file: the processor fetches the 16 rows that belong to a token and its two predecessors.
#pragma once
#include "../engine.h"

namespace qwen4 {

struct Grams {
    explicit Grams(const core::File & file);
    // For tokens text[from] to text[from + count - 1] of a chat: [count][HASHES][128] in FP32. What was guessed wrong is simply not asked for again
    void rows(const int32_t * text, size_t from, size_t count, float * to) const;
    // The same for one token with the two before it, -1 if there is none. For guesses, whose older tokens are on their path
    void row(int64_t token, int64_t before, int64_t before2, float * to) const;
    // How rows that are not in the system's cache come from the disk. true: first the system is told all of them (F_RDADVISE), so that the disk has them all at once, then they are read
    static bool ahead;
private:
    void numbers(int64_t token, int64_t before, int64_t before2, int64_t * to) const;       // of the table's rows
    void fetch(const int64_t * numbers, size_t count, float * to) const;
    const core::File & file;
    const core::File::Place * table;
    std::vector<uint64_t> factors, sizes, starts;
    int64_t end = 0;                // a token that cuts off everything before it
};

}  // namespace qwen4
