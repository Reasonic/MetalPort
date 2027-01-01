// How long Qwen4's rows of the n-gram table take, from the disk and from the system's cache: t_grams MODEL. Processor and disk only, a few MB of memory.
// Two ways in turns: all rows with pread, as many at a time as there are cores, and with the advice to the disk before it (Grams::ahead). Made-up tokens, so nearly every row
// is on a page that nobody has read. Behind a rest of 20 ms, as between two checks. Then the same rows once more, now from the cache.
#include "../../../metalport/gguf/core/qwen4/grams.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <unistd.h>
#include <vector>

int main(int argc, char ** argv) { @autoreleasepool {
    if (argc != 2) return 2;
    const core::File file(argv[1]);
    qwen4::Grams grams(file);
    std::mt19937_64 luck(std::random_device{}());
    std::vector<float> to(16*2048), again(16*2048);
    printf("rows of text  way             from the disk, ms: middle   best of 10 in 100   worst of 10 in 100     from the cache: middle\n");
    for (const int rows : {1, 4, 8, 16}) {
        std::vector<double> cold[2], warm[2];
        for (int i = 0; i < 80; ++i) {
            const int way = i%2;
            qwen4::Grams::ahead = way;
            std::vector<int32_t> text(size_t(rows + 2));
            for (auto & t : text) t = int32_t(luck()%240000);
            for (int turn = 0; turn < 2; ++turn) {
                usleep(20000);
                const auto began = std::chrono::steady_clock::now();
                grams.rows(text.data(), 2, size_t(rows), turn ? again.data() : to.data());
                (turn ? warm : cold)[way].push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - began).count());
            }
            if (!std::equal(to.begin(), to.begin() + rows*2048, again.begin())) { printf("other numbers the second time\n"); return 1; }
        }
        for (int way = 0; way < 2; ++way) {
            std::sort(cold[way].begin(), cold[way].end()); std::sort(warm[way].begin(), warm[way].end());
            const size_t n = cold[way].size();
            printf("%12d  %-14s %28.2f %20.2f %20.2f %26.2f\n", rows, way ? "told before" : "pread alone", cold[way][n/2], cold[way][n/10], cold[way][n*9/10], warm[way][n/2]);
        }
    }
} }
