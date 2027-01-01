// t_muse_draft_words CORE_FOLDER TARGET.gguf DRAFT.gguf ROWS: the draft's 16 best words through the small table (draft.words.small), against the whole table on the same chip.
// DRAFT is from make_small_table.py. ROWS: recorded inputs of the output table, FP16 [n][6656], of texts that the small table was not made from.
// Every word that both find has to have the same score, and no row may lose its place. Words that the small table misses are counted: they cost guesses, not answers.
// Then the times of both, in turns, and of every step alone.
// clang++ -std=c++20 -O2 -fobjc-arc -framework Foundation -framework Metal -framework IOKit t_muse_draft_words.mm CORE/{engine,resident,file,q4_tiles16,q4_rows32}.mm CORE/muse/{table,unit}.mm CORE/muse_draft/{small,plain}.mm
#include "../../../metalport/gguf/core/engine.h"
#include "../../../metalport/gguf/core/muse_draft.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
using namespace core;
namespace D = muse_draft;

static const Way & way(const Engine & e, const Layer & l, const char * part, bool plain) {
    for (const auto & w : ways()) if (!strcmp(w.part, part) && w.fits(e.chip, l) && e.has(w) && (strstr(w.name, ".plain") != nullptr) == plain) return w;
    fail("no way for %s", part);
}
static size_t load(Engine & e, File & f, const char * name, Layer & l, const std::string & order) {
    const auto & p = f.tensors.at(std::string(name) + ".weight");
    Tensor t; t.type = p.type; std::copy(p.ne, p.ne + 3, t.ne); t.order = order;
    std::vector<uint8_t> bytes(p.bytes);
    f.read(p, bytes.data());
    size_t size = p.bytes;
    if (order == "file") { t.data.buffer = e.room(size); memcpy(t.data.buffer.contents, bytes.data(), size); }
    else {
        const auto & o = *std::find_if(orders().begin(), orders().end(), [&](const Order & x) { return order == x.name; });
        if (o.fits && !o.fits(t, bytes.data())) fail("%s does not fit the order %s", name, order.c_str());
        t.data.buffer = e.room(size = o.bytes(t));
        o.make(e.chip, t, bytes.data(), (uint8_t *) t.data.buffer.contents);
    }
    l.weights[name] = t;
    return size;
}

int main(int argc, char ** argv) { @autoreleasepool {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    if (argc < 5) fail("usage: CORE_FOLDER TARGET DRAFT ROWS");
    Engine engine({argv[1]});
    printf("%s\n", engine.chip.device.name.UTF8String);
    muse::Layer table, end;
    { Tensor t; t.type = "Q4_K"; t.ne[0] = muse::WIDTH; t.ne[1] = muse::TOKENS; table.weights["output"] = t; }
    const Way & whole = way(engine, table, "muse.table", false);
    File target(argv[2]), draft(argv[3]);
    load(engine, target, "output", table, whole.orders.at("output"));
    for (const char * name : {"small_table", "small_asks"}) { const auto & p = draft.tensors.at(std::string(name) + ".weight"); Tensor t; t.type = p.type; std::copy(p.ne, p.ne + 3, t.ne); end.weights[name] = t; }
    const Way & small = way(engine, end, "draft.words", false), & plain = way(engine, end, "draft.words", true);
    size_t size = load(engine, draft, "small_asks", end, "file");
    size += load(engine, draft, "small_table", end, small.orders.at("small_table"));
    printf("%s, %.0f MB beside %s\n", small.name, double(size)/1e6, whole.name);

    D::Places p;
    const auto room = [&](size_t bytes) { return Span{engine.room(bytes)}; };
    constexpr size_t GUARD = 64;
    p.input16 = room(ROWS*D::WIDTH*2); p.factor = room(ROWS*4); p.sums = room(ROWS*(D::WIDTH/256)*4); p.scores = room(size_t(ROWS)*D::TOKENS*4); p.scratch = room(D::Places::SCRATCH);
    p.ids = room((ROWS*D::BEST + GUARD)*4); p.unary = room((ROWS*D::BEST + GUARD)*4); p.raw = true; p.table_way = &whole; p.table_layer = &table;
    const Span check = room(sizeof(Check));
    std::ifstream file(argv[4], std::ios::binary | std::ios::ate);
    if (!file) fail("no %s", argv[4]);
    std::vector<__fp16> all(size_t(file.tellg())/2);
    file.seekg(0); file.read((char *) all.data(), std::streamsize(all.size()*2));
    const int count = int(all.size()/D::WIDTH);

    const auto set = [&](int from, int rows) {
        auto * x = (__fp16 *) p.input16.buffer.contents; auto * f = (float *) p.factor.buffer.contents, * s = (float *) p.sums.buffer.contents;
        for (int r = 0; r < rows; ++r) {
            memcpy(x + r*D::WIDTH, &all[size_t((from + r)%count)*D::WIDTH], D::WIDTH*2);
            f[r] = float(1 << r%3);
            for (int b = 0; b < D::WIDTH/256; ++b) { float v = 0; for (int i = 0; i < 256; ++i) v += float(x[r*D::WIDTH + b*256 + i]); s[r*(D::WIDTH/256) + b] = v; }
        }
    };
    const auto run = [&](const Way & w, int rows, int times) {
        ((Check *) check.buffer.contents)->rows = uint32_t(rows);
        Encoder e;
        e.engine = &engine; e.check = e.checks = check; e.rows = rows;
        id<MTLCommandBuffer> b = engine.trace ? nil : [engine.queue commandBuffer];
        if (b) e.enc = [b computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        for (int i = 0; i < times; ++i) { w.encode(e, end, p, rows); e.round = 1; e.wait(); }
        if (!b) return 0.0;
        [e.enc endEncoding]; [b commit]; [b waitUntilCompleted];
        if (b.error) fail("%s", b.error.localizedDescription.UTF8String);
        return (b.GPUEndTime - b.GPUStartTime)*1e6/times;
    };
    struct Row { int id[D::BEST]; float value[D::BEST]; };
    bool bad = false;
    const auto take = [&](const Way & w, int rows, std::vector<Row> & to) {
        auto * ids = (int *) p.ids.buffer.contents; auto * values = (float *) p.unary.buffer.contents;
        for (size_t i = 0; i < ROWS*D::BEST + GUARD; ++i) { ids[i] = -7; values[i] = 12345; }
        run(w, rows, 1);
        for (int r = 0; r < rows; ++r) { Row x; memcpy(x.id, ids + r*D::BEST, sizeof x.id); memcpy(x.value, values + r*D::BEST, sizeof x.value); to.push_back(x); }
        for (size_t i = size_t(rows)*D::BEST; i < ROWS*D::BEST + GUARD; ++i) if (ids[i] != -7 || values[i] != 12345) { bad = true; printf("WRONG: %s wrote behind its %d rows\n", w.name, rows); break; }
    };
    for (int rows : {16, 8, 1, 3, 9}) {
        std::vector<Row> right, got;
        for (int from = 0; from + rows <= (rows >= 8 ? count : 40); from += rows) { set(from, rows); take(plain, rows, right); take(small, rows, got); }
        int lost[3] = {}, order = 0, missing = 0; double far = 0, high = 0;
        for (size_t r = 0; r < right.size(); ++r) for (int k = 0; k < D::BEST; ++k) {
            const Row & a = right[r], & b = got[r];
            if (b.id[k] < 0 || b.id[k] >= D::TOKENS) ++missing;
            if (k && !(b.value[k - 1] >= b.value[k])) ++order;
            high = std::max(high, double(std::abs(a.value[k])));
            const int * at = std::find(b.id, b.id + D::BEST, a.id[k]);
            if (at == b.id + D::BEST) { ++lost[2]; lost[1] += k < 4; lost[0] += k < 1; } else far = std::max(far, double(std::abs(b.value[at - b.id] - a.value[k])));
        }
        const double n = double(right.size());
        // about one in 200 of the 4 best is missed in the study. More than 2 of 100 means a fault in a kernel
        const bool ok = !missing && !order && far <= 1e-3*high && lost[1] <= .02*4*n + 2;
        bad |= !ok;
        printf("%2d rows, %4.0f in all: lost of the best word %.2f%%, of the best 4 %.2f%%, of the 16 %.2f%%. Largest difference of a score %.1e of %.0f%s\n", rows, n, 100*lost[0]/n, 25*lost[1]/n, 6.25*lost[2]/n, far, high, ok ? "" : "  WRONG");
        if (missing || order) printf("   %d places without a word, %d not in order\n", missing, order);
    }
    for (int rows : {1, 7, 8, 15, 16}) {
        std::vector<double> a, b;
        set(100, rows);
        for (int i = 0; i < 12; ++i) { const double x = run(small, rows, 4), y = run(plain, rows, 4); if (i) { a.push_back(x); b.push_back(y); } }
        std::sort(a.begin(), a.end()); std::sort(b.begin(), b.end());
        printf("%2d rows: %.0f us (%.0f to %.0f), with the whole table %.0f (%.0f to %.0f)\n", rows, a[5], a[0], a[10], b[5], b[0], b[10]);
    }
    for (int rows : {8, 16}) {
        engine.trace = true;
        set(100, rows); run(small, rows, 2); engine.times.clear();
        for (int i = 0; i < 20; ++i) { run(small, rows, 1); run(plain, rows, 1); }
        printf("every step alone, %d rows, us:", rows);
        for (const auto & [name, t] : engine.times) printf("  %s %.0f", name.c_str(), t.first/t.second*1e6);
        puts("");
        engine.trace = false;
    }
    // WATTS=5: each way for so many seconds without a break, in turns, with the times of day, to find the power in a log of the chip (words_joules.py)
    if (const double seconds = getenv("WATTS") ? atof(getenv("WATTS")) : 0; seconds > 0) {
        set(100, 16);
        for (int turn = 0; turn < 8; ++turn) {
            const bool first = turn%4 == 0 || turn%4 == 3;
            const Way & w = first ? small : plain;
            const int each = first ? 24 : 8;
            const auto day = [](std::chrono::system_clock::time_point t) { const time_t c = std::chrono::system_clock::to_time_t(t); char b[16]; strftime(b, sizeof b, "%H:%M:%S", localtime(&c)); return std::string(b); };
            const auto start = std::chrono::system_clock::now();
            auto end = start; int passes = 0;
            while (std::chrono::duration<double>(end - start).count() < seconds) { run(w, 16, each); passes += each; end = std::chrono::system_clock::now(); }
            printf("watts %s %s %s %d %.4f\n", w.name, day(start).c_str(), day(end).c_str(), passes, std::chrono::duration<double>(end - start).count()*1e3/passes);
        }
    }
    puts(bad ? "FAILED" : "all right");
    return bad;
} }
