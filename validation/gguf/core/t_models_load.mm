// How long the system takes to prepare the Neural Engine's models: each one's loading time. t_models_load FOLDER     FOLDER: the Core ML models of long Muse prompts
// What it prepared it keeps in ~/Library/Caches/NAME OF THE PROGRAM OR ITS BUNDLE/com.apple.e5rt.e5bundlecache/BUILD OF MACOS
#include "../../../metalport/gguf/core/units.h"
#include <cstdio>
#include <string>
#include <time.h>

int main(int argc, char ** argv) { @autoreleasepool {
    if (argc != 2) return 2;
    const auto now = [] { return double(clock_gettime_nsec_np(CLOCK_UPTIME_RAW))*1e-9; };
    const double start = now();
    int models = 0;
    for (const char * shape : {"6656x19968", "19968x6656"}) for (const char * size : {"-128", "-256", "-384", "-512", "-small", ""}) @autoreleasepool {
        core::Neural one;
        const double from = now();
        if (!one.load(std::string(argv[1]) + "/" + shape + size + ".mlmodelc")) { printf("%s%s is not there\n", shape, size); continue; }
        printf("%.2f ", now() - from); ++models;
    }
    printf("s: %d models in %.2f s\n", models, now() - start);
#ifdef OTHER
    printf("(other bytes in this program: %d)\n", OTHER);
#endif
    return !models;
} }
