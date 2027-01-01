// t_muse_read CORE_FOLDER TARGET.gguf DRAFT.gguf PROMPTS [VISITS]: from how many tokens on a Muse prompt is read faster by all units of the chip together than in the
// GPU's own pieces, the draft's steps included. Both ways in turns in one process, the other one first at every second visit.
// PROMPTS: lines "name id id ...", put one behind the other until there are enough tokens. CORE_MODELS: folder of Core ML models, without it the GPU reads long pieces alone.
// LENGTHS="64 100 190": which lengths. STORED=2000 BEHIND="48 190": then these lengths behind so many stored tokens, as after a kept beginning or chat. PIECES=N: the GPU's own pieces only up to so many tokens. At the end: the memory of the whole process.
// Fails if the scores of the last token differ by more than KL 0.02. Another best token alone is no fault with INT8, if the two were close: then it says how close.
#include "../../../metalport/gguf/core/muse_draft/writer.h"
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <mach/mach.h>
#include <sstream>

using namespace core;
static double now() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }
static std::vector<int> numbers(const char * name, const char * other) { const char * v = getenv(name); std::istringstream s(v ? v : other); std::vector<int> all; for (int n; s >> n;) all.push_back(n); return all; }
static double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v.empty() ? 0 : v[v.size()/2]; }
static void memory(const char * when) {
    task_vm_info_data_t all; mach_msg_type_number_t count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, task_info_t(&all), &count) == KERN_SUCCESS)
        printf("memory of the process %s: %.2f GB, at most %.2f\n", when, double(all.phys_footprint)/1e9, double(all.ledger_phys_footprint_peak)/1e9);
}

int main(int argc, char ** argv) { @autoreleasepool {
    if (argc < 5) fail("usage: CORE_FOLDER TARGET DRAFT PROMPTS [VISITS]");
    setvbuf(stdout, nullptr, _IOLBF, 0);
    const auto lengths = numbers("LENGTHS", "48 64 100 140 190 256 300 400 600 1000 1024 1025 1280 1281 2000 3900");
    const int visits = argc > 5 ? atoi(argv[5]) : 3, own = numbers("PIECES", "1000")[0], room = 4096;
    std::vector<int32_t> text;
    { std::ifstream f(argv[4]); std::string line, name; while (std::getline(f, line)) { std::istringstream s(line); s >> name; for (int t; s >> t;) text.push_back(t); } }
    need(text.size() > 100, "no prompts");
    for (size_t i = 0; text.size() < size_t(room); ++i) text.push_back(text[i]);

    Engine engine({argv[1]});
    const double began = now();
    auto target = open_model(engine, argv[2], room, false);
    muse_draft::Writer writer(engine, *target, argv[3]);
    printf("%s, loaded in %.1f s, pieces of up to %d by the GPU, models %s\n", engine.chip.device.name.UTF8String, (now() - began)/1e3, target->most, engine.models.empty() ? "none" : "there");
    target->together = 1;
    need(target->piece(room, 0) == room, "this model can't read long pieces here");
    const auto chat = writer.chat();
    const int words = target->vocabulary();
    std::vector<float> of[2];           // the last scores of each way
    const auto best = [&](const std::vector<float> & s) { return int(std::max_element(s.begin(), s.end()) - s.begin()); };
    const auto apart = [&] {            // KL of the second way from the first
        double sum[2] = {}, kl = 0; const double top[2] = {of[0][size_t(best(of[0]))], of[1][size_t(best(of[1]))]};
        for (int w = 0; w < 2; ++w) for (const float s : of[w]) sum[w] += std::exp(s - top[w]);
        for (size_t i = 0; i < size_t(words); ++i) { const double p = of[0][i] - top[0] - std::log(sum[0]), q = of[1][i] - top[1] - std::log(sum[1]); kl += std::exp(p)*(p - q); }
        return kl;
    };
    int stored = 0;                 // tokens in front, read once. What comes behind them is overwritten each time
    const auto read = [&](int n, bool all) {
        target->together = all ? 1 : Model::NEVER;
        chat->stored = stored; chat->kept = 0;
        const double from = now();
        const float * s = writer.read(*chat, text.data() + stored, n);
        const double ms = now() - from;
        of[all].assign(s, s + words);
        return ms;
    };
    for (const bool all : {false, true}) { const double ms = read(200, all), again = read(200, all); printf("the first 200 tokens after loading, %s: %.0f ms, the second time %.0f\n", all ? "together" : "GPU pieces", ms, again); }
    memory("with both ways ready");
    int bad = 0;
    const auto table = [&](const std::vector<int> & lengths) {
        int crossing = -1;
        printf("tokens   GPU pieces   together%s\n", stored ? (", behind " + std::to_string(stored) + " stored ones").c_str() : "");
        for (const int n : lengths) @autoreleasepool {
            if (stored + n > room) continue;
            std::vector<double> ms[2];
            for (int v = 0; v < visits; ++v) for (int w = 0; w < 2; ++w) {
                const int way = (v + w)%2;
                if (!way && n > own) continue;
                ms[way].push_back(read(n, way));
            }
            const double a = median(ms[0]), b = median(ms[1]);
            printf("%6d  ", n);
            if (ms[0].empty()) printf("        -   "); else printf(" %7.0f ms  ", a);
            printf("%7.0f ms  (", b);
            for (const auto & list : ms) { for (const double t : list) printf(" %.0f", t); printf(&list == ms ? " |" : " )"); }
            if (!ms[0].empty()) {
                const double kl = apart();
                printf("  KL %.1e", kl);
                if (!(kl < 0.02)) { ++bad; printf(" TOO FAR"); }
                if (const int x = best(of[0]), y = best(of[1]); x != y) printf(", other best token: %d was %.3f ahead of %d, now %.3f behind", x, double(of[0][size_t(x)] - of[0][size_t(y)]), y, double(of[1][size_t(y)] - of[1][size_t(x)]));
                if (b >= a) crossing = -1; else if (crossing < 0) crossing = n;
            }
            printf("\n");
        }
        if (crossing > 0) printf("together is faster from %d tokens on, of the lengths here\n", crossing); else printf("together is not faster at the longest length with both ways\n");
    };
    table(lengths);
    if (const int front = numbers("STORED", "2000")[0]) { chat->forget(); read(front, true); stored = front; table(numbers("BEHIND", "32 64 100 190 400 1000")); }
    memory("at the end");
    printf(bad ? "FAILED at %d lengths\n" : "good\n", bad);
    return bad != 0;
} }
