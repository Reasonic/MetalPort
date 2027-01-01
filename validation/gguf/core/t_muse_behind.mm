// Are long Muse prompts as close to stock llama.cpp behind stored tokens as in one go? The same places of the same text, read with other cuts.
// t_muse_behind MODEL KERNELS DUMP CUT...     DUMP comes from muse_dump.cpp. CUT: 0 for the prompt in one go, 2000,120 for 2,000 tokens and then 120 each, every one behind what is stored
// CUT starts: for a dump made with STARTS. Each run of places behind one another is the end of a prompt of its own that begins at token 0
// CORE_MODELS: folder of Core ML models, without it the GPU works alone, in INT4 on chips without a matrix unit. For each cut: KL at all of the dump's places, and apart for those behind stored tokens
// BEHIND_OUT=NAME: the scores of each cut in NAME-FRONT-STEP.dump, in the dump's form for muse_far.cpp. The streams in it are all 0
// Fails only if a value is no number: this looks for a cause, the rule for accuracy is t_muse_nll's
#include "../../../metalport/gguf/core/model.h"
#include "../../../metalport/gguf/core/muse/long.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>

static double apart(const float * a, const float * b) {         // KL of a from b
    const size_t n = size_t(muse::TOKENS);
    const double ma = *std::max_element(a, a + n), mb = *std::max_element(b, b + n);
    double za = 0, zb = 0, kl = 0;
    for (size_t i = 0; i < n; ++i) { za += std::exp(a[i] - ma); zb += std::exp(b[i] - mb); }
    for (size_t i = 0; i < n; ++i) if (const double p = std::exp(b[i] - mb)/zb; p > 0) kl += p*((b[i] - mb - std::log(zb)) - (a[i] - ma - std::log(za)));
    return kl;
}

int main(int argc, char ** argv) { @autoreleasepool {
    if (argc < 5) return 2;
    setvbuf(stdout, nullptr, _IOLBF, 0);
    setenv("CORE_LONG", "1", 1);
    FILE * f = fopen(argv[3], "rb");
    int head[3];
    if (!f || fread(head, 4, 3, f) != 3) { printf("no dump\n"); return 1; }
    const int n = head[0]; const size_t rows = size_t(head[2]);
    std::vector<int32_t> ids(size_t(n), 0), at(rows, 0);
    std::vector<float> stock(rows*muse::TOKENS), all_ours(stock.size());
    const off_t streams = off_t(head[1])*off_t(rows)*muse::WIDTH*4;
    if (fread(ids.data(), 4, ids.size(), f) != ids.size() || fread(at.data(), 4, rows, f) != rows || fseeko(f, streams, SEEK_CUR) || fread(stock.data(), 4, stock.size(), f) != stock.size()) { printf("the dump is too short\n"); return 1; }
    fclose(f);
    core::Engine engine({argv[2]});
    const auto whole = core::open_model(engine, argv[1], n, false);
    auto * model = muse::long_of(*whole);
    if (!model) { printf("this model has no long prompts here\n"); return 1; }
    const auto chat = whole->chat();
    bool good = true;
    for (int a = 4; a < argc; ++a) @autoreleasepool {
        int front = 0, step = 0;
        const bool starts = !strcmp(argv[a], "starts");
        std::vector<int> ends;                  // of prompts that all begin at token 0
        if (starts) { for (size_t r = 0; r < rows; ++r) if (r + 1 == rows || at[r + 1] != at[r] + 1) ends.push_back(at[r] + 1); }
        else sscanf(argv[a], "%d,%d", &front, &step);
        struct Place { double kl; int token, inside, piece; bool same; };
        std::vector<Place> all;
        long products = 0;
        chat->forget();
        size_t turn = 0;
        for (int from = 0, count; starts ? turn < ends.size() : from < n; starts ? int(++turn) : from += count) @autoreleasepool {
            count = starts ? ends[turn] : std::min(n - from, !from && front ? front : step ? step : n);
            if (starts) chat->forget();
            const int least = starts && turn ? ends[turn - 1] : from;
            std::vector<size_t> mine;
            model->asked.clear();
            for (size_t r = 0; r < rows; ++r) if (at[r] >= least && at[r] < from + count) { mine.push_back(r); model->asked.push_back(at[r] - from); }
            whole->read(*chat, ids.data() + from, count);
            products += model->neural_products;
            const float * ours = mine.empty() ? nullptr : (const float *) ((const char *) model->answers.buffer.contents + model->answers.at);
            for (size_t i = 0; i < mine.size(); ++i) {
                std::copy_n(ours + i*muse::TOKENS, muse::TOKENS, all_ours.data() + mine[i]*muse::TOKENS);
                const float * x = ours + i*muse::TOKENS, * y = stock.data() + mine[i]*muse::TOKENS;
                all.push_back({apart(x, y), at[mine[i]], at[mine[i]] - from, count, std::max_element(x, x + muse::TOKENS) - x == std::max_element(y, y + muse::TOKENS) - y});
            }
        }
        model->asked.clear();
        if (const char * name = getenv("BEHIND_OUT")) {
            const std::string to = std::string(name) + "-" + std::to_string(front) + "-" + std::to_string(step) + ".dump";
            FILE * o = fopen(to.c_str(), "wb");
            const bool written = o && fwrite(head, 4, 3, o) == 3 && fwrite(ids.data(), 4, ids.size(), o) == ids.size() && fwrite(at.data(), 4, rows, o) == rows && !fseeko(o, streams, SEEK_CUR) && fwrite(all_ours.data(), 4, all_ours.size(), o) == all_ours.size();
            if (!o || fclose(o) || !written) { printf("could not write %s\n", to.c_str()); return 1; }
        }
        printf("cut %s, %ld products by the Neural Engine\n", argv[a], products);
        const int limit = front ? front : 2000;         // in one go: the same places as with 2,000 in front
        for (const bool behind : {false, true}) {
            std::vector<Place> some;
            for (const auto & p : all) if (!behind || p.token >= limit) some.push_back(p);
            if (some.empty()) continue;
            double sum = 0; size_t same = 0;
            for (const auto & p : some) { sum += p.kl; same += p.same; good = good && std::isfinite(p.kl); }
            std::sort(some.begin(), some.end(), [](const Place & x, const Place & y) { return x.kl > y.kl; });
            printf("  %-17s %zu places: KL mean %.2e, middle %.2e, same best token %zu. Furthest:", behind ? ("from " + std::to_string(limit) + " on,").c_str() : "all,", some.size(), sum/double(some.size()), some[some.size()/2].kl, same);
            for (size_t i = 0; i < std::min<size_t>(4, some.size()); ++i) printf("  token %d (%d of a piece of %d) %.1e%s", some[i].token, some[i].inside, some[i].piece, some[i].kl, some[i].same ? "" : " OTHER");
            printf("\n");
        }
    }
    printf(good ? "done\n" : "FAILED: some are no numbers\n");
    return !good;
} }
