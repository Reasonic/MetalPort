// Our engine's long Muse prompts on texts, against stock's log probabilities from muse_nll.cpp: the change of perplexity and its error.
// t_muse_nll MODEL KERNELS FILE ...     CORE_MODELS: folder of Core ML models. One line for each file, then one for each length over all its files.
// STORED=N: the first N tokens of each piece are read on their own before, and only places behind them are counted.
// The error is the standard error over the means of the pieces. Says "below 1%" if change + 2 errors is, but decides nothing else.
#include "../../../metalport/gguf/core/model.h"
#include "../../../metalport/gguf/core/muse/long.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <map>

static void say(const char * name, const std::vector<double> & means, int same, int places) {
    double mean = 0, off = 0;
    for (const double x : means) mean += x/double(means.size());
    for (const double x : means) off += (x - mean)*(x - mean);
    const double change = (std::exp(-mean) - 1)*100, error = means.size() > 1 ? std::sqrt(off/double(means.size() - 1)/double(means.size()))*std::exp(-mean)*100 : 1e9;
    printf("%-28s perplexity %+.3f%% +- %.3f, with 2 errors %+.3f%%: %s. Best token the same at %d of %d places (%.2f%%), %zu pieces\n", name, change, error, change + 2*error,
        change + 2*error < 1 ? "below 1%" : "NOT below 1%", same, places, 100.0*same/places, means.size());
}

int main(int argc, char ** argv) { @autoreleasepool {
    if (argc < 4) return 2;
    setvbuf(stdout, nullptr, _IOLBF, 0);
    setenv("CORE_LONG", "1", 1);
    core::Engine engine({argv[2]});
    const auto whole = core::open_model(engine, argv[1], 4096, false);
    auto * model = muse::long_of(*whole);
    if (!model) { printf("this model has no long prompts here\n"); return 1; }
    const auto chat = whole->chat();
    const int stored = getenv("STORED") ? atoi(getenv("STORED")) : 0;
    std::map<int, std::vector<double>> all;
    std::map<int, std::pair<int, int>> best;
    int products = 0, repeated = 0, replaced = 0;
    for (int a = 3; a < argc; ++a) {
        FILE * f = fopen(argv[a], "rb");
        int head[3];
        const auto want = [&](void * v, size_t n) { if (!f || fread(v, 4, n, f) != n) { printf("%s is too short\n", argv[a]); exit(1); } };
        want(head, 3);
        const int n = head[0], pieces = head[1], written = head[2];
        core::need(stored >= 0 && stored < n - 2, "STORED");
        std::vector<double> means;
        int same = 0;
        model->asked.clear();
        int skipped = 0;
        for (int i = n/4; i < n - 1; i += 2) { if (i < stored) ++skipped; else model->asked.push_back(i - stored); }
        const int places = int(model->asked.size());
        core::need(places + skipped == written, "places of the file");
        for (int p = 0; p < pieces; ++p) @autoreleasepool {
            std::vector<int32_t> ids(size_t(n), 0);
            struct Place { float value; int best; };
            std::vector<Place> stock(static_cast<size_t>(written));
            want(ids.data(), ids.size()); want(stock.data(), stock.size()*2);
            chat->forget();
            if (stored) { const auto asked = std::move(model->asked); model->asked.clear(); whole->read(*chat, ids.data(), stored); model->asked = asked; products += model->neural_products; repeated += model->repeated; replaced += model->replaced; }
            whole->read(*chat, ids.data() + stored, n - stored);
            stock.erase(stock.begin(), stock.begin() + skipped);
            const auto * scores = (const float *) ((const char *) model->answers.buffer.contents + model->answers.at);
            std::vector<double> mine(static_cast<size_t>(places));
            auto * to = mine.data();
            std::vector<int> bests(static_cast<size_t>(places));
            auto * to_best = bests.data();
            const int * at = model->asked.data();
            const int32_t * tokens = ids.data() + stored;
            dispatch_apply(size_t(places), DISPATCH_APPLY_AUTO, ^(size_t i) {
                const float * l = scores + i*muse::TOKENS;
                const auto top = int(std::max_element(l, l + muse::TOKENS) - l);
                double sum = 0;
                for (int j = 0; j < muse::TOKENS; ++j) sum += std::exp(double(l[j]) - l[top]);
                to[i] = double(l[tokens[at[i] + 1]]) - l[top] - std::log(sum); to_best[i] = top;
            });
            double mean = 0;
            for (size_t i = 0; i < size_t(places); ++i) { mean += (mine[i] - double(stock[i].value))/places; same += bests[i] == stock[i].best; }
            if (!std::isfinite(mean)) { printf("%s, piece %d: no number\n", argv[a], p); return 1; }
            means.push_back(mean); all[n].push_back(mean);
            products += model->neural_products; repeated += model->repeated; replaced += model->replaced;
        }
        fclose(f);
        best[n].first += same; best[n].second += places*pieces;
        std::string name = argv[a];
        say(name.substr(name.rfind('/') + 1).c_str(), means, same, places*pieces);
    }
    for (const auto & [n, means] : all) say(("ALL, " + std::to_string(n) + " tokens").c_str(), means, best[n].first, best[n].second);
    printf("Neural Engine: %d products, %d tried again, %d done by the processor\n", products, repeated, replaced);
    return 0;
} }
