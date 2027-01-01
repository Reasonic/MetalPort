// From how many tokens on Muse's prompts are read by all units of the chip if nobody asks for anything, and that it is so. t_muse_from MODEL KERNELS FILE.nll
// Expected: M5 with up to 10 GPU cores 512 and 512 behind stored tokens, M1 to M4 with a matrix unit of the processor 140 and 145, never on other chips and without CORE_MODELS. FILE.nll comes from muse_nll.cpp and gives the tokens
#include "../../../metalport/gguf/core/model.h"
#include "../../../metalport/gguf/core/muse/long.h"
#include "../../../metalport/gguf/core/units.h"
#include <chrono>
#include <cstdio>
#include <cstdlib>

int main(int argc, char ** argv) { @autoreleasepool {
    if (argc != 4) return 2;
    setvbuf(stdout, nullptr, _IOLBF, 0);
    unsetenv("CORE_LONG");
    FILE * f = fopen(argv[3], "rb");
    int head[3];
    if (!f || fread(head, 4, 3, f) != 3 || head[0] < 2048) { printf("no tokens\n"); return 1; }
    std::vector<int32_t> ids(size_t(head[0]), 0);
    if (fread(ids.data(), 4, ids.size(), f) != ids.size()) { printf("no tokens\n"); return 1; }
    fclose(f);
    core::Engine engine({argv[2]});
    const auto & chip = engine.chip;
    const auto model = core::open_model(engine, argv[1], 4096, false);
    constexpr int NEVER = core::Model::NEVER;
    const bool on = !engine.models.empty() && (chip.unit ? chip.cores > 0 && chip.cores <= 10 : core::cores_ready());
    const int first = !on ? NEVER : chip.unit ? 512 : 140, behind = !on ? NEVER : chip.unit ? 512 : 145;
    auto * whole = on ? muse::long_of(*model) : nullptr;
    if (on && !whole) { printf("FAILED: no long prompts here\n"); return 1; }
    if (whole) whole->settle();
    printf("%s, %d GPU cores, models %s: all units from %d tokens, behind stored ones from %d\n", chip.device.name.UTF8String, chip.cores, engine.models.empty() ? "none" : "there", model->long_from(0), model->long_from(1000));
    bool good = model->long_from(0) == first && model->long_from(1000) == behind;
    const auto chat = model->chat();
    if (whole) for (const int stored : {0, 1000}) for (const int less : {1, 0}) {
        const int n = (stored ? behind : first) - less;
        chat->forget();
        if (stored) model->read(*chat, ids.data(), stored);
        whole->neural_products = 0;
        const auto start = std::chrono::steady_clock::now();
        model->read(*chat, ids.data() + stored, n);
        const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start).count();
        const bool right = (whole->neural_products > 0) == !less && chat->stored == stored + n && !whole->repeated && !whole->replaced;
        printf("  %d tokens behind %d: %.0f ms, %d products by the Neural Engine%s\n", n, stored, ms, whole->neural_products, right ? "" : ", WRONG");
        good = good && right;
    }
    printf(good ? "passed\n" : "FAILED\n");
    return good ? 0 : 1;
} }
