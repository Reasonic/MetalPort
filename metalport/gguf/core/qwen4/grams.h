// The large table of Qwen4's n-gram embeddings, 11.5 GB. It stays in the file: the processor fetches the 16 rows that belong to a token and its two predecessors.
#pragma once
#include "../engine.h"
struct mp_rows;

namespace qwen4 {

struct Grams {
    explicit Grams(const core::File & file);
    ~Grams();
    Grams(const Grams &) = delete;
    // For tokens text[from] to text[from + count - 1] of a chat: [count][HASHES][128] in FP32. What was guessed wrong is simply not asked for again
    void rows(const int32_t * text, size_t from, size_t count, float * to) const;
    // The same for one token with the two before it, -1 if there is none. For guesses, whose older tokens are on their path
    void row(int64_t token, int64_t before, int64_t before2, float * to) const;
    // These tokens will come: their rows are fetched from now on, and nobody waits for it. Only saves time, and only with the store
    void soon(const int32_t * text, size_t from, size_t count) const;
    // Where rows come from. STORE: memory of our own for single rows, with threads that read many at once (row_store.h). The others go through the system's file cache: READ each row by itself, TOLD first says all
    // of them to the disk (F_RDADVISE). CORE_GRAMS=read, told or store. Without the store's memory or threads it's READ
    enum From { STORE, READ, TOLD } from = STORE;
private:
    void numbers(int64_t token, int64_t before, int64_t before2, int64_t * to) const;       // of the table's rows
    void fetch(const int64_t * numbers, size_t count, float * to) const;
    std::vector<int64_t> numbers(const int32_t * text, size_t from, size_t count) const;
    mp_rows * store = nullptr;
    const core::File & file;
    const core::File::Place * table;
    std::vector<uint64_t> factors, sizes, starts;
    int64_t end = 0;                // a token that cuts off everything before it
};

}  // namespace qwen4
