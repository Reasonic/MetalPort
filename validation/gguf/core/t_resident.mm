// The watch over weights held ready goes on behind its callers: several ends and new beginnings, and an owner that is gone before the watch ends. Processor only, no device: nothing is really held.
// clang++ -std=c++20 -fobjc-arc -I metalport/gguf/core validation/gguf/core/t_resident.mm metalport/gguf/core/resident.mm -framework Metal -framework Foundation -o t_resident
// CORE_KEEP=0.05 MallocScribble=1 ./t_resident        MallocScribble: memory that was given back is overwritten, so that a late use of it shows
#include "resident.h"
#include <cstdio>
#include <unistd.h>

int main() { @autoreleasepool {
    if (core::Resident::keep() != 0.05) { printf("set CORE_KEEP=0.05\n"); return 2; }
    core::Resident all(nil);
    for (int i = 0; i < 40; ++i) { all.touch(); usleep(i % 4 == 3 ? 120000 : 20000); }       // work while the watch runs, and after it ended
    for (int i = 0; i < 20; ++i) { core::Resident gone(nil); gone.touch(); gone.wait(); }
    usleep(200000);
    const auto before = all.cost().times;
    all.touch(); usleep(200000);
    if (all.cost().times < before) { printf("the count of renewals is wrong\n"); return 1; }
    printf("ok\n");
} }
