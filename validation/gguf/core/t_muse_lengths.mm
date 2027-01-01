// From which length on all units together read a Muse prompt sooner than the GPU does in pieces of up to 256 tokens. Both in turns in one program.
// t_muse_lengths MODEL KERNELS FILE.nll LENGTH,LENGTH,... RUNS SECONDS     FILE.nll comes from muse_nll.cpp, its first piece gives the tokens. CORE_MODELS: folder of Core ML models
// BY=1: only all units together, the processor by 64 tokens and by 16 in turns
// STORED=N: behind the first N tokens, read once
// SECONDS: rest before each prompt. A question after a pause finds the chip slowed down, one right after another doesn't. Time: from the call to the scores of the last token
#include "../../../metalport/gguf/core/model.h"
#include "../../../metalport/gguf/core/muse/long.h"
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <sstream>
#include <time.h>
#include <unistd.h>

int main(int argc, char ** argv) { @autoreleasepool {
    if (argc != 7) return 2;
    setvbuf(stdout, nullptr, _IOLBF, 0);
    FILE * f = fopen(argv[3], "rb");
    int head[3];
    if (!f || fread(head, 4, 3, f) != 3) { printf("no tokens\n"); return 1; }
    std::vector<int32_t> ids(size_t(head[0]), 0);
    if (fread(ids.data(), 4, ids.size(), f) != ids.size()) { printf("no tokens\n"); return 1; }
    fclose(f);
    core::Engine engine({argv[2]});
    const auto whole = core::open_model(engine, argv[1], 4096, false);
    if (!muse::long_of(*whole)) { printf("this model has no long prompts here\n"); return 1; }
    const auto chat = whole->chat();
    const int runs = atoi(argv[5]);
    const double rest = atof(argv[6]);
    const auto now = [] { return double(clock_gettime_nsec_np(CLOCK_UPTIME_RAW))*1e-6; };
    int best = 0;
    const bool by = getenv("BY") && atoi(getenv("BY"));
    const int stored = getenv("STORED") ? atoi(getenv("STORED")) : 0;
    if (stored) { core::need(stored > 0 && stored < int(ids.size()), "STORED"); setenv("CORE_LONG", "1", 1); whole->read(*chat, ids.data(), stored); printf("behind %d stored tokens\n", stored); }
    const auto read = [&](int n, bool together, double rest) {
        setenv("CORE_LONG", together || by ? "1" : "1000000", 1);
        if (by) muse::long_of(*whole)->by = together ? 16 : 64;
        if (stored) { chat->stored = stored; chat->kept = 0; } else chat->forget();
        usleep(useconds_t(rest*1e6));
        const double from = now();
        const float * s = whole->read(*chat, ids.data() + stored, n);
        const double ms = now() - from;
        best = int(std::max_element(s, s + muse::TOKENS) - s);
        return ms;
    };
    std::stringstream list(argv[4]);
    for (std::string one; std::getline(list, one, ',');) @autoreleasepool {
        const int n = atoi(one.c_str());
        if (n < 2 || stored + n > int(ids.size())) { printf("%d tokens: not in the file\n", n); return 1; }
        std::vector<double> ms[2];
        int token[2] = {};
        for (int i = 0; i < 2; ++i) read(n, i, 0);      // the first time makes the memory
        for (int r = 0; r < runs; ++r) for (int i = 0; i < 2; ++i) { ms[i].push_back(read(n, i, rest)); token[i] = best; }
        for (auto & v : ms) std::sort(v.begin(), v.end());
        const double pieces = ms[0][size_t(runs/2)], together = ms[1][size_t(runs/2)];
        if (by) {
            printf("%5d tokens, %.1f s of rest: by 64 %6.0f ms (%.0f to %.0f), by 16 %6.0f ms (%.0f to %.0f), %+.0f ms, best token %s\n", n, rest, pieces, ms[0].front(), ms[0].back(), together, ms[1].front(), ms[1].back(),
                together - pieces, token[0] == token[1] ? "the same" : "ANOTHER");
            continue;
        }
        printf("%5d tokens, %.1f s of rest: pieces %6.0f ms (%.0f to %.0f), together %6.0f ms (%.0f to %.0f), %+.0f%%, best token %s\n", n, rest, pieces, ms[0].front(), ms[0].back(), together, ms[1].front(), ms[1].back(),
            (together/pieces - 1)*100, token[0] == token[1] ? "the same" : "ANOTHER");
    }
    return 0;
} }
