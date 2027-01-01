// See grams.h. A row's number is a hash of the token with one or two of its predecessors: 8 rows for each of the two.
#include "grams.h"
#include "../qwen4.h"
#include "../../row_store.h"
#include <dispatch/dispatch.h>
#include <climits>
#include <cstring>
#include <fcntl.h>
#include <unistd.h>

namespace qwen4 {
using namespace core;
constexpr int VALUE = WIDTH/HASHES, EACH = HASHES/2;
constexpr size_t BYTES = VALUE/32*18;                                   // IQ4_NL: for each 32 values an FP16 factor and 16 bytes

static const File::Place * table_of(const File & file) {
    const auto it = file.tensors.find("per_layer_token_embd.weight");
    if (it == file.tensors.end()) fail("This model file is not one the new engine was made for: it has no %s", "per_layer_token_embd");
    return &it->second;
}
Grams::Grams(const File & file) : file(file), table(table_of(file)) {
    const auto list = [&](const char * name, size_t n) {
        const auto it = file.lists.find(std::string("qwen4exp.ple.") + name);
        need(it != file.lists.end() && it->second.size() >= n, "the file's keys for the n-gram embeddings");
        for (double v : it->second) need(v >= 0 && v < 0x1p63, "the file's keys for the n-gram embeddings");
        return std::vector<uint64_t>(it->second.begin(), it->second.end());
    };
    const auto number = [&](const char * name) { const auto it = file.numbers.find(std::string("qwen4exp.ple.") + name); return it == file.numbers.end() ? -1 : int64_t(it->second); };
    need(number("ngram_size") == 3 && number("heads_per_ngram") == EACH && number("conv_kernel") == 4 && table->type == "IQ4_NL" && table->ne[0] == VALUE, "other n-gram embeddings than this engine knows");
    factors = list("layer_multipliers", 3); sizes = list("head_vocab_sizes", HASHES); starts = list("head_offsets", HASHES);
    end = number("eos_token_id");
    for (int h = 0; h < HASHES; ++h) {
        const uint64_t all = uint64_t(table->ne[1]), size = sizes[size_t(h)];
        need(size && size <= all && starts[size_t(h)] <= all - size, "the n-gram table is too short");
    }
    if (const char * v = getenv("CORE_GRAMS")) { from = !strcmp(v, "read") ? READ : !strcmp(v, "told") ? TOLD : STORE; need(from != STORE || !strcmp(v, "store"), "CORE_GRAMS is read, told or store"); }
    if (from != STORE) return;
    const auto setting = [](const char * name, int other) { const char * v = getenv(name); return v ? atoi(v) : other; };
    char path[PATH_MAX], why[200] = "its path is unknown";
    if (!fcntl(file.cached[size_t(table->part)], F_GETPATH, path)) store = mp_rows_open(path, table->at, uint32_t(BYTES), uint64_t(table->ne[1]), uint64_t(setting("CORE_GRAMS_MB", 128)) << 20, setting("CORE_GRAMS_READERS", 64), why, sizeof(why));
    if (!store) { from = READ; fprintf(stderr, "the n-gram table is read without a store of its own: %s\n", why); }
}
Grams::~Grams() { mp_rows_close(store); }
void Grams::numbers(int64_t token, int64_t before, int64_t before2, int64_t * to) const {
    if (before < 0) before = end;
    if (before == end || before2 < 0) before2 = end;                   // the end of a text cuts off all before it, but not the token after it
    uint64_t mixed = uint64_t(token)*factors[0] ^ uint64_t(before)*factors[1];
    for (int h = 0; h < HASHES; ++h) {
        if (h == EACH) mixed ^= uint64_t(before2)*factors[2];
        to[h] = int64_t(mixed%sizes[size_t(h)] + starts[size_t(h)]);
    }
}
// A row in the file is IQ4_NL
static void unpack(const uint8_t * b, float * v) {
    static const float LEVELS[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    for (size_t n = 0; n < VALUE/32; ++n, v += 32) {
        __fp16 d; memcpy(&d, b + n*18, 2);
        for (int k = 0; k < 16; ++k) { const uint8_t x = b[n*18 + 2 + size_t(k)]; v[k] = float(d)*LEVELS[x & 15]; v[16 + k] = float(d)*LEVELS[x >> 4]; }
    }
}
void Grams::fetch(const int64_t * numbers, size_t count, float * to) const {
    if (from == STORE) {
        const std::vector<int32_t> list(numbers, numbers + count);              // the store takes no table with more rows than fit
        std::vector<uint8_t> all(count*BYTES);
        need(!mp_rows_get(store, list.data(), count, all.data()), "reading the n-gram table failed");
        for (size_t i = 0; i < count; ++i) unpack(all.data() + i*BYTES, to + i*VALUE);
        return;
    }
    __block bool bad = false;
    if (from == TOLD) dispatch_apply(count, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t i) {
        radvisory what = {off_t(table->at + size_t(numbers[i])*BYTES), int(BYTES)};
        fcntl(file.cached[size_t(table->part)], F_RDADVISE, &what);         // only advice: if it fails, pread fetches the row
    });
    // Most rows are in the system's cache. Those that aren't come from the disk, many at once
    dispatch_apply(count, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t i) {
        uint8_t b[BYTES];
        if (pread(file.cached[size_t(table->part)], b, BYTES, off_t(table->at + size_t(numbers[i])*BYTES)) != ssize_t(BYTES)) { bad = true; return; }
        unpack(b, to + i*VALUE);
    });
    need(!bad, "reading the n-gram table failed");
}
std::vector<int64_t> Grams::numbers(const int32_t * text, size_t from, size_t count) const {
    std::vector<int64_t> n(count*HASHES);
    for (size_t i = 0; i < count; ++i) { const size_t t = from + i; numbers(text[t], t ? text[t - 1] : -1, t > 1 ? text[t - 2] : -1, n.data() + i*HASHES); }
    return n;
}
void Grams::soon(const int32_t * text, size_t from, size_t count) const {
    if (!store) return;
    const auto n = numbers(text, from, count);
    const std::vector<int32_t> list(n.begin(), n.end());
    mp_rows_ahead(store, list.data(), list.size());
}
void Grams::row(int64_t token, int64_t before, int64_t before2, float * to) const {
    int64_t n[HASHES];
    numbers(token, before, before2, n);
    fetch(n, HASHES, to);
}
void Grams::rows(const int32_t * text, size_t from, size_t count, float * to) const {
    const auto n = numbers(text, from, count);
    fetch(n.data(), n.size(), to);
}

}  // namespace qwen4
