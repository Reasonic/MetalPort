// A long Muse prompt cut into pieces in several ways, in turns. t_muse_cuts MODEL KERNELS FILE.nll RUNS CUT...     CUT: 640,640,1
// FILE.nll comes from muse_nll.cpp, its first piece gives the tokens, repeated if a prompt is longer: only times count. CORE_MODELS: folder of Core ML models. Cuts of the same prompt next to each other
#include "../../../metalport/gguf/core/model.h"
#include "../../../metalport/gguf/core/muse/long.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <numeric>
#include <sstream>

int main(int argc, char ** argv) { @autoreleasepool {
    if (argc < 6) return 2;
    setvbuf(stdout, nullptr, _IOLBF, 0);
    setenv("CORE_LONG", "1", 1);
    FILE * f = fopen(argv[3], "rb");
    int head[3];
    if (!f || fread(head, 4, 3, f) != 3) { printf("no tokens\n"); return 1; }
    std::vector<int32_t> ids(size_t(head[0]), 0);
    if (fread(ids.data(), 4, ids.size(), f) != ids.size()) { printf("no tokens\n"); return 1; }
    fclose(f);
    while (ids.size() < 4096) ids.push_back(ids[ids.size() - size_t(head[0]) + 1]);
    core::Engine engine({argv[2]});
    const auto whole = core::open_model(engine, argv[1], 4096, false);
    auto * model = muse::long_of(*whole);
    if (!model) { printf("this model has no long prompts here\n"); return 1; }
    const auto chat = whole->chat();
    const int runs = atoi(argv[4]);
    struct Way { std::string name; std::vector<int> cut; std::vector<double> ms; int best = 0; };
    std::vector<Way> ways;
    for (int a = 5; a < argc; ++a) {
        Way w{argv[a], {}, {}};
        std::stringstream list(argv[a]);
        for (std::string one; std::getline(list, one, ',');) w.cut.push_back(atoi(one.c_str()));
        ways.push_back(w);
    }
    const auto length = [](const Way & w) { return std::accumulate(w.cut.begin(), w.cut.end(), 0); };
    for (size_t from = 0; from < ways.size();) @autoreleasepool {
        size_t to = from;
        const int n = length(ways[from]);
        while (to < ways.size() && length(ways[to]) == n) ++to;
        for (int r = -1; r < runs; ++r) for (size_t i = from; i < to; ++i) {      // the first round makes the memory
            model->cuts = ways[i].cut;
            chat->forget();
            const float * s = whole->read(*chat, ids.data(), n);
            if (r >= 0) ways[i].ms.push_back(model->total*1e3);
            ways[i].best = int(std::max_element(s, s + muse::TOKENS) - s);
        }
        printf("%d tokens:\n", n);
        for (size_t i = from; i < to; ++i) {
            auto & w = ways[i];
            std::sort(w.ms.begin(), w.ms.end());
            printf("  %-40s %6.0f ms (%.0f to %.0f), %.2f ms a token, best token %s\n", w.name.c_str(), w.ms[w.ms.size()/2], w.ms.front(), w.ms.back(), w.ms[w.ms.size()/2]/n, w.best == ways[from].best ? "the same" : "ANOTHER");
        }
        from = to;
    }
    printf("%.0f MB in use\n", double(engine.chip.device.currentAllocatedSize)/1e6);
    return 0;
} }
