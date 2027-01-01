// t_prompt CORE_FOLDER MODEL.gguf TOKENS[,TOKENS ...] [LENGTH ...]: how long a new chat's prompt takes until the scores of its last token are there, for a model that takes pieces of up to 1,024 rows (Qwen4).
// TOKENS: a text's tokens as numbers. LENGTH: 65, 190, 1100 and 3900 without a list. Each length gets a stretch of the text that no other one has.
//   cold    the first time that this text is read, so what the processor fetches from the SSD (n-gram rows) isn't in memory yet. Pieces of 512 rows with the first text, 1,024 with the second, and so on in turns
//   then    the first text again, TURNS times with pieces of 256, 512 and 1,024 in turns: the median
//   KL      the last token's scores beside those of a chat that was read in checks of 16 rows. Only a gross fault ends with an error (LIMIT): one token's distance says little, as some places of a text turn any rounding
//           into 1e-2 and more. t_piece with NOISE compares it with noise of each part's own size, and t_prompt_loss says what it costs
// DRAFT=FILE: the draft reads along, as in a server. Then also: how long with the draft's rows all at once and in sets of 16, and are its keys and values the same but for rounding? Without a server, a template
// and the choice of the token.
#include "../../../metalport/gguf/core/qwen4_draft/writer.h"
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <iterator>
#include <sstream>
#include <unistd.h>

using namespace core;
constexpr int SIZES[] = {256, 512, 1024}, WARM = 1100;
static const int TURNS = getenv("CORE_TURNS") ? atoi(getenv("CORE_TURNS")) : 3;
constexpr double LIMIT = 0.1;
static double now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static double distance(const float * is, const float * should, size_t n) {          // KL
    const double a = *std::max_element(should, should + n), b = *std::max_element(is, is + n);
    double as = 0, bs = 0, kl = 0;
    for (size_t i = 0; i < n; ++i) { as += std::exp(should[i] - a); bs += std::exp(is[i] - b); }
    for (size_t i = 0; i < n; ++i) { const double p = should[i] - a - std::log(as); kl += std::exp(p)*(p - (is[i] - b - std::log(bs))); }
    return std::isfinite(kl) ? kl : 1e9;
}

int main(int argc, char ** argv) { @autoreleasepool {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    need(argc >= 4, "usage: t_prompt CORE_FOLDER MODEL.gguf TOKENS[,TOKENS ...] [LENGTH ...]");
    std::vector<int> lengths;
    for (int a = 4; a < argc; ++a) lengths.push_back(atoi(argv[a]));
    if (lengths.empty()) lengths = {65, 190, 1100, 3900};
    int all = 0, longest = WARM;
    for (const int n : lengths) { need(n > 0, "a length is a number of tokens"); all += n; longest = std::max(longest, n); }
    std::vector<std::vector<int32_t>> texts;
    std::stringstream names(argv[3]);
    for (std::string name; std::getline(names, name, ',');) {
        std::ifstream f(name);
        texts.emplace_back((std::istream_iterator<int32_t>(f)), std::istream_iterator<int32_t>());
        need(int(texts.back().size()) >= all + WARM, "a text is too short for all lengths");
    }
    setenv("CORE_PIECE", std::to_string(WIDEST).c_str(), 1);
    Engine engine({argv[1]});
    auto model = open_model(engine, argv[2], longest + ROWS, false);
    need(model->in_sets() && model->most == WIDEST, "this model takes no pieces of 1,024 rows");
    std::unique_ptr<qwen4_draft::Writer> writer;
    if (getenv("DRAFT")) { writer = std::make_unique<qwen4_draft::Writer>(engine, *model, getenv("DRAFT")); writer->walk(); }       // as in engine_c.mm
    model->list();
    const size_t words = size_t(model->vocabulary());
    for (const auto & t : texts) for (const int32_t id : t) need(id >= 0 && size_t(id) < words, "no such token");
    std::vector<float> scores;
    const auto read = [&](const int32_t * ids, int n, int size) { @autoreleasepool {
        auto chat = writer ? writer->chat() : model->chat();
        model->most = size;
        const double from = now();
        const float * s = writer ? writer->read(*chat, ids, n) : model->read(*chat, ids, n);
        const double ms = now() - from;
        scores.assign(s, s + words);
        return ms;
    } };
    if (getenv("CORE_FIRST")) {                     // only the first prompt after the start, as somebody meets it who opens the app and asks at once. CORE_FIRST=S: after S seconds
        const int made = engine.late;
        usleep(useconds_t(1e6*atof(getenv("CORE_FIRST"))));
        for (const int n : lengths) { const double once = read(texts[0].data(), n, WIDEST), again = read(texts[0].data(), n, WIDEST); printf("first: %4d tokens %8.1f ms, then again %8.1f ms\n", n, once, again); }
        printf("kernels prepared %d, missing %d\n", engine.prepared, engine.late - made);
        return 0;
    }
    for (const int size : SIZES) read(texts[0].data() + all, WARM, size);           // the kernels are ready, and the chip is awake
    if (getenv("FRESH")) {                          // what a prompt costs that nobody has read before: each length along all texts, every stretch once and then again. The n-gram table should be out of macOS's memory at the start
        for (const int n : lengths) {
            std::vector<double> more;
            for (size_t t = 0; t < texts.size(); ++t) for (size_t at = 0; at + size_t(n) <= texts[t].size(); at += size_t(n)) {
                const int missed = engine.late;
                const double first = read(texts[t].data() + at, n, WIDEST);
                const int missing = engine.late - missed;
                const double second = read(texts[t].data() + at, n, WIDEST);
                more.push_back(first - second);
                printf("fresh: text %zu from %5zu, %4d tokens: first %8.1f ms, again %8.1f, so %+6.1f. Kernels that nobody had prepared: %d\n", t + 1, at, n, first, second, first - second, missing);
            }
            std::sort(more.begin(), more.end());
            if (!more.empty()) printf("fresh: %4d tokens, %zu stretches: a first reading takes %+.1f ms longer in the middle, %+.1f to %+.1f\n", n, more.size(), more[more.size()/2], more.front(), more.back());
        }
        return 0;
    }
    if (engine.stamps || engine.trace) {            // CORE_PARTS=1 or CORE_TRACE=1: only where the time goes, by length, for each part or each step
        for (const int n : lengths) {
            read(texts[0].data(), n, WIDEST);
            engine.times.clear();
            double ms = 0;
            for (int i = 0; i < 3; ++i) ms += read(texts[0].data(), n, WIDEST)/3;
            printf("%d tokens, %.1f ms\n", n, ms);
            engine.report(3);
        }
        return 0;
    }

    bool good = true, other = false;
    const auto place = [&](size_t i) { int at = 0; for (size_t k = 0; k < i; ++k) at += lengths[k]; return at; };
    std::vector<std::vector<std::vector<double>>> again(lengths.size(), std::vector<std::vector<double>>(std::size(SIZES)));
    for (size_t t = 0; t < texts.size(); ++t) for (size_t i = 0; i < lengths.size(); ++i) {
        const int size = SIZES[1 + t%2];
        const double ms = read(texts[t].data() + place(i), lengths[i], size);
        printf("cold: text %zu, %4d tokens, pieces of %d: %8.1f ms, %6.0f tokens/s\n", t + 1, lengths[i], size, ms, 1e3*lengths[i]/ms);
    }
    if (engine.late) { printf("NOT GOOD: %d kernels were needed that nobody had prepared (CORE_LATE=1 names them)\n", engine.late); good = false; }
    std::map<size_t, std::vector<float>> right, one;        // by length: read in checks, and in the smallest pieces that don't end with a check
    std::vector<std::vector<double>> far(lengths.size(), std::vector<double>(std::size(SIZES)));
    for (int turn = 0; turn < TURNS; ++turn) for (size_t i = 0; i < lengths.size(); ++i) for (size_t k = 0; k < std::size(SIZES); ++k) {
        const size_t s = turn%2 ? std::size(SIZES) - 1 - k : k;
        again[i][s].push_back(read(texts[0].data() + place(i), lengths[i], SIZES[s]));
        if (turn) continue;
        std::vector<float> mine = scores;
        if (!right.count(i)) { read(texts[0].data() + place(i), lengths[i], ROWS); right[i] = scores; }
        const int last = (lengths[i] - 1)%SIZES[s] + 1;         // rows of the last piece. Up to ROWS of them are a check, which rounds differently
        if (last > ROWS && !one.count(i)) one[i] = mine;
        if (last <= ROWS) printf("  %d tokens, pieces of %d: the last %d rows are a check, so no comparison of bits\n", lengths[i], SIZES[s], last);
        else if (memcmp(one[i].data(), mine.data(), words*4)) { printf("  %d tokens, pieces of %d: other bits than in the smallest pieces\n", lengths[i], SIZES[s]); other = true; }
        far[i][s] = distance(mine.data(), right[i].data(), words);
        const bool same = std::max_element(mine.begin(), mine.end()) - mine.begin() == std::max_element(right[i].begin(), right[i].end()) - right[i].begin();
        if (far[i][s] > LIMIT) good = false;
        if (!same) printf("  %d tokens, pieces of %d: another best word than in checks of %d rows\n", lengths[i], SIZES[s], ROWS);
    }
    for (size_t i = 0; i < lengths.size(); ++i) {
        printf("again: %4d tokens", lengths[i]);
        for (size_t s = 0; s < std::size(SIZES); ++s) {
            auto & v = again[i][s];
            std::sort(v.begin(), v.end());
            printf(" | pieces of %d: %8.1f ms (%.1f to %.1f), %6.0f tokens/s, KL %.1e", SIZES[s], v[v.size()/2], v.front(), v.back(), 1e3*lengths[i]/v[v.size()/2], far[i][s]);
        }
        printf("\n");
    }
    if (writer) for (size_t i = 0; i < lengths.size(); ++i) {
        std::vector<double> ms[2];
        std::vector<__fp16> kept[2];
        model->most = 512;
        for (int turn = 0; turn < 6; ++turn) @autoreleasepool {
            const int once = (turn + turn/2)%2;
            writer->draft.whole = once;
            auto chat = writer->chat();
            const double from = now();
            writer->read(*chat, texts[0].data() + place(i), lengths[i]);
            ms[once].push_back(now() - from);
            const id<MTLBuffer> b = (id<MTLBuffer>) static_cast<qwen4_draft::Memory &>(*chat->extra).held[0];
            if (kept[once].empty()) kept[once].assign((const __fp16 *) b.contents, (const __fp16 *) b.contents + b.length/2);
        }
        double off = 0; size_t rows = 0;
        for (size_t at = 0; at + qwen4_draft::HEAD <= kept[0].size(); at += qwen4_draft::HEAD) {
            double d = 0, n = 0;
            for (size_t k = at; k < at + qwen4_draft::HEAD; ++k) { const double x = kept[0][k], y = kept[1][k]; d += (x - y)*(x - y); n += x*x; }
            if (n > 0) ++rows;
            if (d > 0 || !std::isfinite(d)) off = std::max(off, n > 0 && std::isfinite(d) ? std::sqrt(d/n) : 1e9);
        }
        for (auto & v : ms) std::sort(v.begin(), v.end());
        const bool right = off < 1e-2 && rows == size_t(std::min(lengths[i], qwen4_draft::WINDOW - 1))*qwen4_draft::LAYERS*2*qwen4_draft::SHARED;
        if (!right) good = false;
        printf("draft: %4d tokens, in sets of 16 %8.1f ms (%.1f to %.1f), at once %8.1f ms (%.1f to %.1f), %zu keys and values, off by %.1e at most%s\n", lengths[i], ms[0][1], ms[0][0], ms[0][2], ms[1][1], ms[1][0], ms[1][2], rows, off, right ? "" : ", WRONG");
    }
    printf("the same bits for all sizes of pieces: %s\n", other ? "NO" : "yes");
    printf("%s\n", good ? "values good" : "VALUES TOO FAR");         // a distance from checks of ROWS rows. Whether it costs accuracy, only t_prompt_loss can say
    return !good || other ? 1 : 0;
} }
