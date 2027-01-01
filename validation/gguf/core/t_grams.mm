// How long Qwen4's rows of the n-gram table take, from the disk and from memory: t_grams MODEL. Processor and disk only, CORE_GRAMS_MB (128) of memory.
// The ways of grams.h in turns: each row by itself, told to the disk before, the store of single rows, and the store when the rows were asked for 3 ms earlier. Made-up tokens, so nearly every row
// is on a page that nobody has read. Behind a rest of 20 ms, as between two checks. Then the same rows once more, now from memory. All ways have to give the same numbers.
#include "../../../metalport/gguf/core/qwen4/grams.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <memory>
#include <random>
#include <unistd.h>
#include <vector>

int main(int argc, char ** argv) { @autoreleasepool {
    if (argc != 2) return 2;
    const core::File file(argv[1]);
    static const char * const WAYS[] = {"read", "told", "store", "store, 3 ms ahead"};
    std::unique_ptr<qwen4::Grams> grams[4];
    for (int way = 0; way < 4; ++way) {
        setenv("CORE_GRAMS", way == 0 ? "read" : way == 1 ? "told" : "store", 1);
        if (way == 3) continue;
        grams[way] = std::make_unique<qwen4::Grams>(file);
        if (grams[way]->from != (way == 0 ? qwen4::Grams::READ : way == 1 ? qwen4::Grams::TOLD : qwen4::Grams::STORE)) { printf("NOT GOOD: this way isn't there\n"); return 1; }
    }
    std::mt19937_64 luck(std::random_device{}());
    std::vector<float> to(16*2048), again(16*2048);
    printf("rows of text  way                from the disk, ms: middle   best of 10 in 100   worst of 10 in 100     from memory: middle\n");
    for (const int rows : {1, 4, 8, 16}) {
        std::vector<double> cold[4], warm[4];
        for (int i = 0; i < 160; ++i) {
            const int way = i%4;
            const auto & g = *grams[std::min(way, 2)];
            std::vector<int32_t> text(size_t(rows + 2));
            for (auto & t : text) t = int32_t(luck()%240000);
            for (int turn = 0; turn < 2; ++turn) {
                usleep(20000);
                if (way == 3 && !turn) { g.soon(text.data(), 2, size_t(rows)); usleep(3000); }
                const auto began = std::chrono::steady_clock::now();
                g.rows(text.data(), 2, size_t(rows), turn ? again.data() : to.data());
                (turn ? warm : cold)[way].push_back(std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - began).count());
            }
            if (!std::equal(to.begin(), to.begin() + rows*2048, again.begin())) { printf("NOT GOOD: other numbers the second time\n"); return 1; }
            grams[way ? 0 : 2]->rows(text.data(), 2, size_t(rows), again.data());
            if (!std::equal(to.begin(), to.begin() + rows*2048, again.begin())) { printf("NOT GOOD: %s gives other numbers\n", WAYS[way]); return 1; }
        }
        for (int way = 0; way < 4; ++way) {
            std::sort(cold[way].begin(), cold[way].end()); std::sort(warm[way].begin(), warm[way].end());
            const size_t n = cold[way].size();
            printf("%12d  %-18s %24.2f %20.2f %20.2f %23.3f\n", rows, WAYS[way], cold[way][n/2], cold[way][n/10], cold[way][n*9/10], warm[way][n/2]);
        }
    }
    printf("good\n");
} }
