// t_unit_check CORE_FOLDER [MODEL.gguf [DRAFT.gguf]]: the matrix unit's check at the engine's start (metalport/gguf/core/unit_check.h).
// 1. Every combination as our kernels load it, with each number where the unit says, in a wrong order, and with one wrong number: how many sums are wrong. The second must be right on any chip, the last two must be found.
//    With a matrix unit the first must be right too. On an M4 Max it is not for FP16 x FP16, as the matrices lie differently there: that is the control which nobody made up.
// 2. Its time, first and again. For a first start that the system hasn't seen, give a copy of CORE_FOLDER with another name for `rows` (t_start.mm).
// 3. Engines that must refuse: CORE_UNIT_CHECK=2, 4, and =1 where the chip has no matrix unit. And one that must go on though its check didn't run at the first try: 3. With a MODEL 1 and 2 also through mp_open.
//    OPEN_ONLY=1: only mp_open with the MODEL. With CORE_LATE=1 it says how long it waited for the check, which counts at a first start, where the check's kernels are made beside all others.
// 4. Descriptors, number types and tiles in our kernels that the check doesn't have.
#include "../../../metalport/gguf/core/engine.h"
#include "../../../metalport/gguf/core/engine_c.h"
#include "../../../metalport/gguf/core/unit_check.h"
#include <chrono>
#include <cstdio>

using namespace core;
static double now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static std::vector<std::string> found(NSString * text, NSString * pattern) {
    std::vector<std::string> all;
    NSRegularExpression * e = [NSRegularExpression regularExpressionWithPattern:pattern options:0 error:nil];
    for (NSTextCheckingResult * r in [e matchesInString:text options:0 range:NSMakeRange(0, text.length)]) {
        std::string s;
        for (NSUInteger i = 1; i < r.numberOfRanges; ++i) s += (i > 1 ? "/" : "") + std::string([text substringWithRange:[r rangeAtIndex:i]].UTF8String);
        all.push_back(s);
    }
    return all;
}
static bool in(const std::vector<std::string> & all, const std::string & one) { return std::find(all.begin(), all.end(), one) != all.end(); }

int main(int argc, char ** argv) { @autoreleasepool {
    if (argc < 2) fail("usage: CORE_FOLDER [MODEL [DRAFT]]");
    setvbuf(stdout, nullptr, _IOLBF, 0);
    if (getenv("OPEN_ONLY")) {
        need(argc > 2, "OPEN_ONLY needs a MODEL");
        char error[512] = "";
        const double from = now();
        mp_engine * e = mp_open(argv[1], argv[2], argc > 3 ? argv[3] : nullptr, nullptr, 4096, error, sizeof(error));
        printf("mp_open %.0f ms: %s\n", now() - from, e ? "good" : error);
        if (e) mp_close(e);
        return e ? 0 : 1;
    }
    bool good = true;
    unsetenv("CORE_UNIT_CHECK");
    const double began = now();
    Engine engine({argv[1]});
    const double open = now();
    const bool unit = engine.chip.unit;
    printf("%s, family %d, %s matrix unit. The engine's start took %.1f ms\n", engine.chip.device.name.UTF8String, engine.chip.family, unit ? "with a" : "without a", open - began);
    engine.certain();
    if (unit) printf("the check in the background: %.1f ms, and %.1f ms behind the engine's start\n", engine.checked, engine.waited);

    const UnitLoad loads[] = {UnitLoad::ours, UnitLoad::each, UnitLoad::turned, UnitLoad::other};
    std::vector<UnitSums> all[4];
    for (int i = 0; i < 4; ++i) { std::string error; all[i] = unit_sums(engine, loads[i], error); if (!error.empty()) fail("NOT GOOD: %s", error.c_str()); }
    printf("wrong sums                     of | ours | each where the unit says | wrong order | one wrong number\n");
    for (size_t k = 0; k < all[0].size(); ++k) {
        const bool hands = k == 0;      // the others don't load four neighbours
        printf("%-27s %5d | %4d | %4d | %4d | %4d\n", all[0][k].name.c_str(), all[0][k].of, all[0][k].wrong, all[1][k].wrong, all[2][k].wrong, all[3][k].wrong);
        if (all[1][k].wrong && (hands || unit)) { printf("NOT GOOD: wrong though each number is where the unit says\n"); good = false; }
        if (hands && !all[2][k].wrong) { printf("NOT GOOD: a wrong order isn't found\n"); good = false; }
        if (!all[3][k].wrong) { printf("NOT GOOD: a wrong number isn't found\n"); good = false; }
        if (unit && all[0][k].wrong) { printf("NOT GOOD: our way is wrong here\n"); good = false; }
    }
    printf("again, ms:");
    for (int i = 0; i < 8; ++i) { const double from = now(); unit_check(engine); printf(" %.1f", now() - from); }
    printf("\n");

    const bool lies = unit_check(engine).size();          // our way is wrong on this chip
    fail_throws = true;
    for (const char * how : {"2", "1", "3", "4"}) {
        setenv("CORE_UNIT_CHECK", how, 1);
        const bool must = *how == '2' || *how == '4' || (*how == '1' && lies);
        std::string said, mp;
        try { Engine e({argv[1]}); e.certain(); } catch (const Failure & f) { said = f.what(); }
        try { Engine e({argv[1]}); e.pipeline("unit_check_look", 16); } catch (const Failure & f) { mp = f.what(); }
        printf("CORE_UNIT_CHECK=%s: %s\n", how, said.empty() ? "goes on" : said.c_str());
        if (said.empty() == must || mp != said) { printf("NOT GOOD: it %s\n", mp != said ? "gave a kernel out" : must ? "had to refuse" : "refused"); good = false; }
        if (argc < 3 || *how > '2') continue;
        char error[512] = "";
        const double from = now();
        mp_engine * e = mp_open(argv[1], argv[2], argc > 3 ? argv[3] : nullptr, nullptr, 4096, error, sizeof(error));
        printf("  mp_open with the model, %.0f ms: %s\n", now() - from, e ? "goes on" : error);
        if (!e != must) { printf("NOT GOOD\n"); good = false; }
        if (e) mp_close(e);
    }
    unsetenv("CORE_UNIT_CHECK");

    NSString * folder = @(argv[1]), * check = nil;
    std::map<std::string, NSString *> texts;
    for (NSString * name in [NSFileManager.defaultManager enumeratorAtPath:folder]) {
        if (![name.pathExtension hasPrefix:@"metal"]) continue;
        NSString * text = [NSString stringWithContentsOfFile:[folder stringByAppendingPathComponent:name] encoding:NSUTF8StringEncoding error:nil];
        if ([name isEqual:@"unit_check.metal"]) check = text; else texts[name.UTF8String] = text;
    }
    // as they are written. T, SOME: a tile's rows, compared below. R and C are 32 and 256. RELAX is true
    const std::vector<std::string> KNOWN = {"16, 32, 32, false, true, false/multiply_accumulate", "T, 32, 256, false, true, true/multiply_accumulate", "T, 32, 64, false, true, true/multiply_accumulate",
        "T, R, C, false, true, true/multiply_accumulate", "SOME, R, 64, false, true, true/multiply_accumulate", "16, 32, 128, false, true, RELAX/multiply", "16, 128, 32, false, false, RELAX/multiply_accumulate"};
    const auto tiles = found(check, @"TILE\\((\\d+), (\\d+)\\)");
    int descriptors = 0, kinds = 0, sizes = 0;
    for (const auto & [name, text] : texts) {
        const auto missing = [&](const std::string & what) { printf("NOT GOOD: the check doesn't have %s of %s\n", what.c_str(), name.c_str()); good = false; };
        for (const auto & d : found(text, @"matmul2d_descriptor\\(([^)]*), matmul2d_descriptor::mode::(\\w+)\\)")) { ++descriptors; if (!in(KNOWN, d)) missing("the descriptor " + d); }
        if (found(text, @"(matmul2d<)").size() != found(text, @"matmul2d_descriptor\\(([^)]*), matmul2d_descriptor::mode::(\\w+)\\)").size()) missing("a product written in another way");
        for (const auto & d : found(text, @"get_(?:left|right)_input_cooperative_tensor<([^>]*)>")) { ++kinds; if (d != "half, half, float") missing("the types " + d); }
        if (name == "muse/unit8.metal") for (const auto & d : found(text, @"SIZE\\((\\d+), (\\d+)\\)")) { ++sizes; if (!in(tiles, d)) missing("the tile " + d); }
        if (name == "muse/long_unit.metal") for (const auto & d : found(text, @"OPEN\\((\\d+)\\)")) { ++sizes; if (!in(tiles, d + "/4")) missing("the tile " + d + "/4"); }
        for (const auto & d : found(text, @"kernel decltype\\(mu_unit_attend<([^>]*)>\\)")) if (d.find("true") == std::string::npos) missing("the attention " + d);
    }
    printf("in our kernels: %d descriptors, %d times types of numbers, %d sizes of tiles\n", descriptors, kinds, sizes);
    if (descriptors < 7 || kinds < 10 || sizes < 15) { printf("NOT GOOD: too few, so it didn't find them all\n"); good = false; }
    printf("%s\n", good ? "good" : "NOT GOOD");
    return good ? 0 : 1;
} }
