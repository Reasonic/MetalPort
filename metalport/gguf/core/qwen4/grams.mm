// See grams.h. A row's number is a hash of the token with one or two of its predecessors: 8 rows for each of the two.
#include "grams.h"
#include "../qwen4.h"
#include <dispatch/dispatch.h>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>

namespace qwen4 {
using namespace core;
constexpr int VALUE = WIDTH/HASHES, EACH = HASHES/2;
constexpr size_t BYTES = VALUE/32*18;                                   // IQ4_NL: for each 32 values an FP16 factor and 16 bytes

Grams::Grams(const File & file) : file(file), table(&file.tensors.at("per_layer_token_embd.weight")) {
    const auto list = [&](const char * name, size_t n) {
        const auto it = file.lists.find(std::string("qwen4exp.ple.") + name);
        need(it != file.lists.end() && it->second.size() >= n, "the file's keys for the n-gram embeddings");
        return std::vector<uint64_t>(it->second.begin(), it->second.end());
    };
    const auto number = [&](const char * name) { const auto it = file.numbers.find(std::string("qwen4exp.ple.") + name); return it == file.numbers.end() ? -1 : int64_t(it->second); };
    need(number("ngram_size") == 3 && number("heads_per_ngram") == EACH && number("conv_kernel") == 4 && table->type == "IQ4_NL" && table->ne[0] == VALUE, "other n-gram embeddings than this engine knows");
    factors = list("layer_multipliers", 3); sizes = list("head_vocab_sizes", HASHES); starts = list("head_offsets", HASHES);
    end = number("eos_token_id");
    for (int h = 0; h < HASHES; ++h) need(int64_t(starts[size_t(h)] + sizes[size_t(h)]) <= table->ne[1], "the n-gram table is too short");
}
void Grams::numbers(int64_t token, int64_t before, int64_t before2, int64_t * to) const {
    if (before < 0) before = end;
    if (before == end || before2 < 0) before2 = end;                   // the end of a text cuts off all before it, but not the token after it
    uint64_t mixed = uint64_t(token)*factors[0] ^ uint64_t(before)*factors[1];
    for (int h = 0; h < HASHES; ++h) {
        if (h == EACH) mixed ^= uint64_t(before2)*factors[2];
        to[h] = int64_t(mixed%sizes[size_t(h)] + starts[size_t(h)]);
    }
}
bool Grams::ahead = getenv("CORE_GRAMS_AHEAD") && atoi(getenv("CORE_GRAMS_AHEAD"));
void Grams::fetch(const int64_t * numbers, size_t count, float * to) const {
    __block bool bad = false;
    if (ahead) dispatch_apply(count, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t i) {
        radvisory what = {off_t(table->at + size_t(numbers[i])*BYTES), int(BYTES)};
        fcntl(file.cached[size_t(table->part)], F_RDADVISE, &what);         // only advice: if it fails, pread fetches the row
    });
    // Most rows are in the system's cache. Those that aren't come from the disk, many at once
    dispatch_apply(count, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t i) {
        static const float LEVELS[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
        uint8_t b[BYTES];
        if (pread(file.cached[size_t(table->part)], b, BYTES, off_t(table->at + size_t(numbers[i])*BYTES)) != ssize_t(BYTES)) { bad = true; return; }
        float * v = to + i*VALUE;
        for (size_t n = 0; n < VALUE/32; ++n) {
            __fp16 d; memcpy(&d, b + n*18, 2);
            for (int k = 0; k < 16; ++k, ++v) { const uint8_t x = b[n*18 + 2 + size_t(k)]; v[0] = float(d)*LEVELS[x & 15]; v[16] = float(d)*LEVELS[x >> 4]; }
            v += 16;
        }
    });
    need(!bad, "reading the n-gram table failed");
}
void Grams::row(int64_t token, int64_t before, int64_t before2, float * to) const {
    int64_t n[HASHES];
    numbers(token, before, before2, n);
    fetch(n, HASHES, to);
}
void Grams::rows(const int32_t * text, size_t from, size_t count, float * to) const {
    std::vector<int64_t> n(count*HASHES);
    for (size_t i = 0; i < count; ++i) { const size_t t = from + i; numbers(text[t], t ? text[t - 1] : -1, t > 1 ? text[t - 2] : -1, n.data() + i*HASHES); }
    fetch(n.data(), n.size(), to);
}

}  // namespace qwen4
