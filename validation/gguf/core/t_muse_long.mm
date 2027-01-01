// Our engine's long Muse prompts against the values of stock llama.cpp, and their time.
// t_muse_long MODEL KERNELS DUMP [both|time|times|trace|pieces|waits|find|fail|turns]     DUMP comes from muse_dump.cpp: the tokens, and of 72 rows the stream after every layer and the scores
// t_muse_long MODEL KERNELS PROMPTS.txt:NAME ...           without stock: this line "NAME id id ..." against our own pieces of up to 99 tokens
//   trace: each step alone. pieces: the same for every piece, and for layers with a window (w) and those that see all tokens (a)
//   waits: what each unit does and what it waits for before, by name, and everything in order for two layers in the middle
//   fail: a Neural Engine product fails on purpose, once and twice in a row: the scores have to stay the same bits
//   times: 6 prompts (LONG_RUNS: another number), and how often the Neural Engine failed. No values, so a prompt from PROMPTS.txt isn't read by our pieces before
//   turns: as before and as now, in turns (before, now, now, before), LONG_TURNS times (2) for each length in LONG_LENGTHS=190,1024 (the whole prompt), and whether the scores stay the same.
//     LONG_SWITCH=hand (default): before is the look over the stored tokens without the matrix unit, last: the whole last layer, both: both, batch: the matrix unit with all tokens of a piece at once. last also compares what a draft reads of three layers. LONG_LOAD=S: after that S seconds of load with the whole prompt, and everything once more
//     LONG_STORED=N: the lengths are of a prompt behind N stored tokens
//   find: the largest number that every step leaves, up to the first that is none
// CORE_MODELS: folder of Core ML models, without it the GPU works alone. CORE_LONG_ROWS=up,down,late: see long.h. LONG_CUT=N: the first N tokens as a prompt of their own
// LONG_TIMES=FILE: with waits or both, every job of the last prompt: unit, from, to in ms, name. With times of every prompt, in FILE-0 to FILE-5
// LONG_OUT=FILE: our values of the dump's rows, in the same form, for muse_far.cpp
//   without a word: the largest and the mean error of each layer's stream, relative to the length of a row, and the scores' errors. Fails above the limit
#include "../../../metalport/gguf/core/model.h"
#include "../../../metalport/gguf/core/muse/long.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <mach/mach.h>
#include <sys/resource.h>
#include <sys/sysctl.h>
#include <time.h>
#include <unistd.h>
#include <sstream>

int main(int argc, char ** argv) { @autoreleasepool {
    if (argc < 4) return 2;
    setvbuf(stdout, nullptr, _IOLBF, 0);
    const std::string what = argc > 4 ? argv[4] : "values";
    const std::string from = argv[3];
    const size_t colon = from.rfind(".txt:");
    std::vector<int32_t> prompt;
    if (colon != std::string::npos) {
        std::ifstream lines(from.substr(0, colon + 4));
        for (std::string line, name; std::getline(lines, line);) { std::istringstream s(line); s >> name; if (name == from.substr(colon + 5)) for (int t; s >> t;) prompt.push_back(t); }
        if (prompt.size() < 100) { printf("no such prompt, or a short one\n"); return 1; }
    }
    FILE * f = prompt.empty() ? fopen(argv[3], "rb") : nullptr;
    int head[3] = {int(prompt.size()), muse::LAYERS, 16};       // tokens, layers, rows
    if (prompt.empty() && (!f || fread(head, 4, 3, f) != 3)) { printf("no dump\n"); return 1; }
    const int n = head[0], layers = head[1], rows = head[2];
    const auto want = [&](auto & v) { if (fread(v.data(), sizeof v[0], v.size(), f) != v.size()) { printf("the dump is too short\n"); exit(1); } };
    std::vector<int32_t> ids(size_t(n), 0), at(size_t(rows), 0);
    std::vector<float> stream(size_t(layers)*size_t(rows)*muse::WIDTH), scores(size_t(rows)*muse::TOKENS);
    if (f) { want(ids); want(at); want(stream); want(scores); fclose(f); }
    else { ids = prompt; for (int r = 0; r < rows; ++r) at[size_t(r)] = n - rows + r; }
    core::Engine engine({argv[2]});
    setenv("CORE_LONG", f ? "1" : "100", 1);
    const auto now = [] { return double(clock_gettime_nsec_np(CLOCK_UPTIME_RAW))*1e-9; };
    // All of the Mac's memory: what nobody can take from the one who has it, and what is free or can be had at once
    const auto wired = [] { vm_statistics64_data_t v = {}; mach_msg_type_number_t size = HOST_VM_INFO64_COUNT; host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t) &v, &size);
        const double page = double(vm_kernel_page_size)/1048576; printf("     the Mac's memory: %.0f MB held fast, %.0f MB free or quickly given back\n", v.wire_count*page, double(v.free_count + v.external_page_count + v.purgeable_count)*page); };
    if (what == "times") wired();
    const double opening = now();
    const auto whole = core::open_model(engine, argv[1], n, false);
    const double opened = now();
    size_t kernels = 0;
    const auto memory = [&] { return double(engine.chip.device.currentAllocatedSize)/1e6; };
    const double before = memory();
    auto * made = muse::long_of(*whole);
    if (!made || layers != muse::LAYERS) { printf("this model has no long prompts here\n"); return 1; }
    muse::Long & model = *made;
    if (what == "times") printf("opening the model %.2f s, then long prompts %.2f s\n", opened - opening, now() - opened);
    kernels = engine.made[1].size();
    const auto chat = whole->chat();
    if (!f && what != "times") {
        int row = 0, seen = 0;                  // first token of the piece, and its tokens
        whole->watch = [&](const char * name, int layer, const float * v, int width) {
            if (std::string(name) != "l_out") return;
            for (size_t r = 0; r < size_t(rows); ++r) if (at[r] >= row && at[r] < row + seen) std::copy(v + size_t(at[r] - row)*muse::WIDTH, v + size_t(at[r] - row + 1)*muse::WIDTH, stream.data() + (size_t(layer)*size_t(rows) + r)*muse::WIDTH);
        };
        for (; row < n; row += seen) {
            seen = std::min({99, whole->most, n - row});       // one check, or `watch` would see only its last part
            const float * s = whole->read(*chat, ids.data() + row, seen);
            if (row + seen == n) std::copy(s, s + muse::TOKENS, scores.data() + size_t(rows - 1)*muse::TOKENS);
        }
        whole->watch = nullptr;
    }
    if (what == "find") {
        bool lost = false;
        model.peek = [&](const char * name, int layer, const void * v, size_t count, bool half) {
            if (lost) return;
            size_t bad = 0, first = 0; double most = 0;
            for (size_t i = 0; i < count; ++i) {
                const double x = half ? double(((const __fp16 *) v)[i]) : double(((const float *) v)[i]);
                if (!std::isfinite(x)) { if (!bad++) first = i; } else most = std::max(most, std::abs(x));
            }
            if (layer < 2 || bad) printf("layer %2d %-20s largest %.4g, %zu of %zu are no numbers%s\n", layer, name, most, bad, count, bad ? (", the first at " + std::to_string(first)).c_str() : "");
            lost = bad;
        };
        chat->forget();
        whole->read(*chat, ids.data(), n);
        model.peek = nullptr;
        printf(lost ? "FAILED\n" : "all are numbers\n");
        if (lost) return 1;
    }
    const int cut = getenv("LONG_CUT") ? atoi(getenv("LONG_CUT")) : 0;
    const auto read = [&] {
        chat->forget();
        if (cut) whole->read(*chat, ids.data(), cut);
        return whole->read(*chat, ids.data() + cut, n - cut);
    };
    const auto room = [&] { task_vm_info_data_t all = {}; mach_msg_type_number_t size = TASK_VM_INFO_COUNT;
        task_info(mach_task_self(), TASK_VM_INFO, (task_info_t) &all, &size);
        printf("long prompts take %.0f MB beside the model and its chat. The whole process: %.0f MB, at most %.0f\n", memory() - before, double(all.phys_footprint)/1048576, double(all.ledger_phys_footprint_peak)/1048576); };
    const auto units = [&] { printf("     GPU %.0f ms, Neural Engine %.0f ms in %d products, processor %.0f ms%s\n", model.chip*1e3, model.neural_time*1e3, int(model.neural_products), model.cores_time*1e3, model.repeated ? (", THE NEURAL ENGINE FAILED: " + std::to_string(model.repeated) + " products tried again, " + std::to_string(model.replaced) + " of them done by the processor").c_str() : ""); };
    // What may slow a prompt down from outside: memory brought back from the disk, memory pressure (1 none, 2 some, 4 much), heat (0 none to 3), and the process's processor time
    const auto used = [] { rusage u; getrusage(RUSAGE_SELF, &u); return double(u.ru_utime.tv_sec + u.ru_stime.tv_sec) + double(u.ru_utime.tv_usec + u.ru_stime.tv_usec)*1e-6; };
    long faults = 0; double spent = 0; int prompts = 0;
    const auto around = [&] {
        rusage u; getrusage(RUSAGE_SELF, &u);
        int pressure = 0; size_t size = sizeof pressure; sysctlbyname("kern.memorystatus_vm_pressure_level", &pressure, &size, nullptr, 0);
        if (prompts++) printf("     since the line before: %ld pages from the disk, %.2f s of processor time; pressure %d, heat %d\n", u.ru_majflt - faults, used() - spent, pressure, int(NSProcessInfo.processInfo.thermalState));
        faults = u.ru_majflt; spent = used();
    };
    const auto write_times = [&](const std::string & to) {          // every job: unit, from, to in ms, name
        FILE * o = fopen(to.c_str(), "w");
        if (!o) return;
        double start = 1e99;
        for (const auto * times : {&model.graphics_times, &model.neural.times, &model.cores.times}) if (!times->empty()) start = std::min(start, times->front().from);
        const auto put = [&](const char * unit, const auto & times) { for (const auto & w : times) fprintf(o, "%s\t%.3f\t%.3f\t%s\n", unit, (w.from - start)*1e3, (w.to - start)*1e3, w.name.c_str()); };
        put("GPU", model.graphics_times); put("Neural Engine", model.neural.times); put("processor", model.cores.times);
        for (const auto & w : model.graphics_times) fprintf(o, "GPU sent\t%.3f\t%.3f\t%s\n", (w.ready - start)*1e3, (w.scheduled - start)*1e3, w.name.c_str());
        fclose(o);
    };
    if (what == "fail") {
        std::vector<std::vector<float>> all;
        double far = 0; bool alike = true;          // the processor sums exactly, the Neural Engine in FP16: INT8 against stock may have KL 2e-2, so this has to stay below it
        read();
        for (const int fails : {0, 1, 2}) {
            model.again = true;
            model.spoil = [&](int product, int attempt, const core::Shared & y) {
                if (product%37 != 5 || attempt >= fails) return false;
                std::fill_n((__fp16 *) y.base, size_t(y.lines)*size_t(y.values), __fp16(NAN));       // what a broken product may leave
                return true;
            };
            const float * s = read();
            all.emplace_back(s, s + muse::TOKENS);
            double za = 0, zb = 0, kl = 0;
            const float * a = all.back().data(), * b = all[0].data(), ma = *std::max_element(a, a + muse::TOKENS), mb = *std::max_element(b, b + muse::TOKENS);
            for (int i = 0; i < muse::TOKENS; ++i) { za += std::exp(double(a[i]) - ma); zb += std::exp(double(b[i]) - mb); }
            for (int i = 0; i < muse::TOKENS; ++i) { const double pb = std::exp(double(b[i]) - mb)/zb; if (pb > 0) kl += pb*((double(b[i]) - mb - std::log(zb)) - (double(a[i]) - ma - std::log(za))); }
            const bool best = std::max_element(a, a + muse::TOKENS) - a == std::max_element(b, b + muse::TOKENS) - b;
            far = std::max(far, std::isfinite(kl) ? kl : 1e9); alike = alike && best;
            printf("%d attempts fail: %.0f ms, %s, KL to none failing %.1e, %s best token\n", fails, model.total*1e3, all.back() == all[0] ? "same bits" : "other bits", kl, best ? "same" : "OTHER");
            units(); around();
        }
        const bool same = all[1] == all[0] && alike && far < 2e-2 && std::isfinite(all[0][0]) && model.replaced;
        printf(same ? "passed\n" : "FAILED\n");
        return !same;
    }
    bool good = true;
    if (what == "turns") {
        std::vector<int> lengths;
        const int behind = getenv("LONG_STORED") ? atoi(getenv("LONG_STORED")) : 0;
        { std::istringstream all(getenv("LONG_LENGTHS") ? getenv("LONG_LENGTHS") : std::to_string(n)); for (std::string one; std::getline(all, one, ',');) lengths.push_back(std::min(n - behind, atoi(one.c_str()))); }
        const int turns = getenv("LONG_TURNS") ? atoi(getenv("LONG_TURNS")) : 2;
        const std::string which = getenv("LONG_SWITCH") ? getenv("LONG_SWITCH") : "hand";
        core::need(which == "hand" || which == "last" || which == "both" || which == "batch", "LONG_SWITCH");
        double took[3] = {};
        // for each run what may explain a slow one: the units' times, memory from the disk, and the processor time of all other programs while it ran, and between the run before and it
        const auto programs = [] {
            std::map<std::string, double> all;      // number and name of a program -> its processor time in s
            FILE * o = popen("/bin/ps -Ao pid=,time=,comm=", "r"); char line[2048];
            while (o && fgets(line, sizeof line, o)) {
                int id = 0, used = 0; char time[64]; if (sscanf(line, "%d %63s %n", &id, time, &used) != 2 || id == getpid()) continue;
                double seconds = 0; std::istringstream parts(time); for (std::string one; std::getline(parts, one, ':');) seconds = seconds*60 + atof(one.c_str());      // m:s, or h:m:s
                std::string name = line + used; while (!name.empty() && name.back() == '\n') name.pop_back();
                name = name.substr(name.rfind('/') + 1); if (name != "ps") all[std::to_string(id) + " " + name] = seconds;
            }
            if (o) pclose(o);
            return all; };
        std::map<std::string, double> others; double others_at = 0; bool noting = false; std::string note; int written = 0;
        const auto others_since = [&] {             // since the last call: cores that the others used, the model preparation and the kernels' compiler in them, and the three largest
            auto all = programs(); const double at = now(), span = at - others_at; std::map<std::string, double> used; double sum = 0;
            for (const auto & o : all) { const auto was = others.find(o.first); const double d = o.second - (was == others.end() ? 0 : was->second); if (d > 0) { used[o.first.substr(o.first.find(' ') + 1)] += d; sum += d; } }
            others = std::move(all); others_at = at;
            std::vector<std::pair<double, std::string>> most; for (const auto & u : used) most.push_back({u.second, u.first}); std::sort(most.rbegin(), most.rend());
            char text[300]; snprintf(text, sizeof text, "%.0f%% of a core in %.1f s (ANECompilerService %.2f s, MTLCompilerService %.2f s; most:", 100*sum/span, span, used["ANECompilerService"], used["MTLCompilerService"]);
            std::string out = text; for (size_t i = 0; i < std::min<size_t>(3, most.size()); ++i) { snprintf(text, sizeof text, " %s %.2f s", most[i].second.c_str(), most[i].first); out += text; }
            return out + ")"; };
        const auto one = [&](int length, bool before) { if (which == "hand" || which == "both") model.by_hand = before; if (which == "last" || which == "both") model.all_last = before; if (which == "batch") model.look_rows = before ? 0 : 64; chat->forget();
            if (behind) whole->read(*chat, ids.data(), behind);
            std::string between; rusage u = {}; if (noting) { between = others_since(); getrusage(RUSAGE_SELF, &u); }
            const long disk = u.ru_majflt;
            const float * s = whole->read(*chat, ids.data() + behind, length); std::vector<float> all(s, s + muse::TOKENS);
            took[0] = model.total*1e3; took[1] = model.chip*1e3; took[2] = model.neural_time*1e3;
            if (noting) {
                if (const char * to = getenv("LONG_TIMES")) write_times(std::string(to) + "-" + std::to_string(length) + "-" + std::to_string(written++) + (before ? "-before" : "-now"));     // now: the token behind it is a prompt too
                const std::string during = others_since(); getrusage(RUSAGE_SELF, &u);
                int pressure = 0; size_t size = sizeof pressure; sysctlbyname("kern.memorystatus_vm_pressure_level", &pressure, &size, nullptr, 0);
                double wait = 0; std::string where; for (const auto * times : {&model.graphics_times, &model.neural.times}) for (size_t i = 0; i < times->size(); ++i) if ((*times)[i].to - (*times)[i].from > wait) { wait = (*times)[i].to - (*times)[i].from; where = (*times)[i].name; }
                char text[700]; snprintf(text, sizeof text, "     %-6s %.0f ms: GPU %.0f, Neural Engine %.0f in %d products (%d repeated, %d replaced), processor %.0f, longest job %.0f ms (%s). %ld pages from the disk, pressure %d, heat %d.", before ? "before" : "now", took[0], took[1], took[2],
                    int(model.neural_products), int(model.repeated), int(model.replaced), model.cores_time*1e3, wait*1e3, where.substr(0, 60).c_str(), u.ru_majflt - disk, pressure, int(NSProcessInfo.processInfo.thermalState));
                note += std::string(text) + " Others: " + during + "; before it: " + between + "\n";
            }
            s = whole->read(*chat, ids.data(), 1); all.insert(all.end(), s, s + muse::TOKENS);          // and one token behind it, which needs every layer's keys and values
            return all; };
        const auto middle = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return (v[(v.size() - 1)/2] + v[v.size()/2])/2; };
        one(lengths[0], true); one(lengths[0], false);          // makes what is made once
        const auto mean = [](const std::vector<double> & v) { double sum = 0; for (const double x : v) sum += x; return sum/double(v.size()); };
        const auto all = [&] {
            for (const int length : lengths) {
                note.clear(); noting = true; others_since();
                std::vector<double> t[2], chip[2], neural[2]; std::vector<float> scores[2];
                for (int i = 0; i < 4*turns; ++i) {
                    const bool before = i%4 == 0 || i%4 == 3;
                    auto s = one(length, before);
                    auto & old = scores[before];
                    if (!old.empty() && old != s) printf("     the same way gave other bits\n");
                    old = std::move(s);
                    t[before].push_back(took[0]); chip[before].push_back(took[1]); neural[before].push_back(took[2]);
                }
                noting = false;
                const auto & a = scores[0], & b = scores[1];
                double za = 0, zb = 0, kl = 0;
                const float ma = *std::max_element(a.begin(), a.begin() + muse::TOKENS), mb = *std::max_element(b.begin(), b.begin() + muse::TOKENS);
                for (int i = 0; i < muse::TOKENS; ++i) { za += std::exp(double(a[size_t(i)]) - ma); zb += std::exp(double(b[size_t(i)]) - mb); }
                for (int i = 0; i < muse::TOKENS; ++i) { const double pb = std::exp(double(b[size_t(i)]) - mb)/zb; if (pb > 0) kl += pb*((double(b[size_t(i)]) - mb - std::log(zb)) - (double(a[size_t(i)]) - ma - std::log(za))); }
                const bool same = std::max_element(a.begin(), a.begin() + muse::TOKENS) - a.begin() == std::max_element(b.begin(), b.begin() + muse::TOKENS) - b.begin();
                good = good && std::isfinite(kl) && (which == "last" || which == "batch" ? a == b : kl < 0.02);
                printf("%5d tokens: before %.0f ms, now %.0f ms, %+.1f%%. GPU %.0f and %.0f, Neural Engine %.0f and %.0f. %s, KL %.1e, %s best token. Each:", length, middle(t[1]), middle(t[0]), 100*(middle(t[0])/middle(t[1]) - 1),
                    middle(chip[1]), middle(chip[0]), middle(neural[1]), middle(neural[0]), a == b ? "same bits" : std::equal(a.begin(), a.begin() + muse::TOKENS, b.begin()) ? "same bits, but not for the token behind it" : "other bits", kl, same ? "same" : "OTHER");
                if (which == "last") {          // the stream before the attention of three layers, as a draft gets it
                    uint64_t sums[2] = {};
                    auto & taken = *whole->lend().taken;
                    const auto own = taken;
                    for (const int layer : {2, 27, muse::LAYERS - 1}) taken[layer] = {};
                    for (const bool before : {true, false}) {
                        model.all_last = before; chat->forget();
                        core::Follow follow;
                        follow.from = length/3;
                        std::vector<core::Span> places;
                        follow.steps = [&](core::Encoder &, const core::Places &, const std::map<int, core::Span> & streams, int) { for (const auto & s : streams) places.push_back(s.second); };
                        whole->start(*chat, ids.data(), length, follow);
                        whole->finish();
                        for (const auto & s : places) { const auto * v = (const uint64_t *) ((const char *) s.buffer.contents + s.at); for (size_t i = 0; i < size_t(length - follow.from)*muse::WIDTH/2; ++i) sums[before] = (sums[before] ^ v[i])*0x100000001b3ull; }
                        good = good && places.size() == 3;
                    }
                    taken = own;
                    good = good && sums[0] == sums[1] && sums[0];
                    printf(" the draft's three layers: %s.", sums[0] == sums[1] && sums[0] ? "same bits" : "OTHER BITS");
                }
                for (int i = 0; i < 2*turns; ++i) printf(" %.0f/%.0f", t[1][size_t(i)], t[0][size_t(i)]);
                printf("\n     mean %.0f ms before, %.0f now, %+.1f%%; slowest %.0f and %.0f\n%s", mean(t[1]), mean(t[0]), 100*(mean(t[0])/mean(t[1]) - 1), *std::max_element(t[1].begin(), t[1].end()), *std::max_element(t[0].begin(), t[0].end()), note.c_str());
            }
        };
        all();
        if (const int load = getenv("LONG_LOAD") ? atoi(getenv("LONG_LOAD")) : 0) {
            const double start = now(); int count = 0;
            note.clear(); noting = true; others_since();
            for (; now() - start < load; ++count) one(n, count%2);
            noting = false; printf("the load's own prompts:\n%s", note.c_str());
            printf("after %.0f s of load with %d prompts of %d tokens, heat %d:\n", now() - start, count, n, int(NSProcessInfo.processInfo.thermalState));
            all();
        }
        printf(good ? "passed\n" : "FAILED\n");
        return !good;
    }
    int last = 0;           // rows at the end of the prompt that the dump has
    while (last < rows && at[size_t(rows - 1 - last)] == n - 1 - last) ++last;
    if (what == "values" || what == "both") {
        const char * out = cut ? nullptr : getenv("LONG_OUT");
        std::vector<float> ours(out ? stream.size() : 0);
        if (out) model.asked = std::vector<int>(at.begin(), at.end());
        std::vector<double> worst(size_t(layers), 0), sum(size_t(layers), 0);
        model.watch = [&](int layer, int, const float * x, int first, int count) {
            for (size_t r = 0; r < size_t(rows); ++r) {
                const int t = at[r] - chat->stored - first;
                if (t < 0 || t >= count) continue;
                const float * a = x + size_t(t)*muse::WIDTH, * b = stream.data() + (size_t(layer)*size_t(rows) + r)*muse::WIDTH;
                if (out) std::copy(a, a + muse::WIDTH, ours.data() + (b - stream.data()));
                double off = 0, all = 0;
                for (int d = 0; d < muse::WIDTH; ++d) { off += std::pow(double(a[d]) - b[d], 2); all += double(b[d])*b[d]; }
                const double e = std::sqrt(off/all);
                worst[size_t(layer)] = std::max(worst[size_t(layer)], e); sum[size_t(layer)] += e;
                if (!(e < 1e9)) worst[size_t(layer)] = 1e9;
            }
            if (chat->stored + first + count == n) printf("layer %2d: mean error %.2e, largest %.2e\n", layer, sum[size_t(layer)]/rows, worst[size_t(layer)]);
        };
        const float * got = read();
        if (out) {
            FILE * o = fopen(out, "wb");
            const auto put = [&](const void * v, size_t count) { if (!o || fwrite(v, 4, count, o) != count) { printf("could not write\n"); exit(1); } };
            put(head, 3); put(ids.data(), ids.size()); put(at.data(), at.size()); put(ours.data(), ours.size()); put((const char *) model.answers.buffer.contents + model.answers.at, scores.size());
            fclose(o);
            model.asked.clear();
        }
        core::need(last > 0, "the dump has no last token");
        {
            const float * a = got, * b = scores.data() + size_t(rows - 1)*muse::TOKENS;
            double za = 0, zb = 0, kl = 0, far = 0;
            const float ma = *std::max_element(a, a + muse::TOKENS), mb = *std::max_element(b, b + muse::TOKENS);
            for (int i = 0; i < muse::TOKENS; ++i) { za += std::exp(double(a[i]) - ma); zb += std::exp(double(b[i]) - mb); far = std::max(far, std::abs(double(a[i]) - b[i])); }
            for (int i = 0; i < muse::TOKENS; ++i) { const double pb = std::exp(double(b[i]) - mb)/zb; if (pb > 0) kl += pb*((double(b[i]) - mb - std::log(zb)) - (double(a[i]) - ma - std::log(za))); }
            const bool same = std::max_element(a, a + muse::TOKENS) - a == std::max_element(b, b + muse::TOKENS) - b;
            printf("token %d: largest error of a score %.3f, KL %.2e, %s best token\n", n - 1, far, kl, same ? "same" : "OTHER");
            good = good && kl < 0.02;
        }
        units();
        // INT8 inputs, with other units or on a GPU with a matrix unit, leave single rows further off: there the layers' means count
        const bool int8 = model.neural_products || model.cores_time > 0 || engine.chip.unit;
        const auto far = int(std::max_element(worst.begin(), worst.end()) - worst.begin());
        const double mean = *std::max_element(sum.begin(), sum.end())/rows;
        printf("the row furthest off is %.2e in layer %d, the highest mean of a layer %.2e; %s has to be below 0.1\n", worst[size_t(far)], far, mean, int8 ? "the mean" : "the row");
        good = good && (int8 ? mean : worst[size_t(far)]) < 0.1;
        printf(good ? "passed\n" : "FAILED\n");
        model.watch = nullptr;
    }
    if (what != "values") {
        model.trace_pieces = what == "pieces"; model.trace = what == "trace" || model.trace_pieces;
        for (int i = 0; i < (what == "times" ? getenv("LONG_RUNS") ? atoi(getenv("LONG_RUNS")) : 6 : 4); ++i) {
            read();
            printf("%s %d tokens: %.0f ms, %.0f tokens/s\n", i ? "  " : "first", n, model.total*1e3, n/model.total);
            units();
            if (what == "times") { if (!i) printf("     %zu kernels made since long prompts were set up\n", engine.made[1].size() - kernels); around(); if (const char * to = getenv("LONG_TIMES")) write_times(std::string(to) + "-" + std::to_string(i)); }
            if (model.trace && i == 1) break;
        }
        room();
        if (what == "times") {          // nothing may look for work that isn't there
            wired();
            const double from = used();
            sleep(5);
            const double busy = used() - from;
            printf("5 s after the last prompt: %.3f s of processor time, %s\n", busy, busy < 0.05 ? "at rest" : "NOT AT REST");
            good = good && busy < 0.05;
            wired();
        }
        if (what == "waits" || what == "both") {
            struct Work { const char * unit; core::Lane::Time t; double gap; };
            std::vector<Work> all;
            const auto take = [&](const char * unit, const std::vector<core::Lane::Time> & times) {
                double end = times.empty() ? 0 : times[0].from;
                for (const auto & w : times) { all.push_back({unit, w, w.from - end}); end = std::max(end, w.to); }
            };
            take("GPU", model.graphics_times); take("Neural Engine", model.neural.times); take("processor", model.cores.times);
            std::map<std::string, std::array<double, 3>> sums;
            for (const auto & w : all) { auto & s = sums[std::string(w.unit) + "  " + w.t.name]; s[0] += 1; s[1] += w.t.to - w.t.from; s[2] += w.gap; }
            printf("number, busy, and waiting before it:\n");
            for (const auto & [name, s] : sums) printf("%5.0f %8.1f ms %8.1f ms  %s\n", s[0], s[1]*1e3, s[2]*1e3, name.c_str());
            std::sort(all.begin(), all.end(), [](const auto & a, const auto & b) { return a.t.from < b.t.from; });
            const double start = all.front().t.from, span = model.total/muse::LAYERS, from = start + 20*span;
            if (const char * to = getenv("LONG_TIMES")) write_times(to);
            printf("in order, from layer 20 on (ms from the prompt's start: from, to, waited):\n");
            for (const auto & w : all) if (w.t.from >= from && w.t.from < from + 2*span)
                printf("  %8.2f %8.2f %6.2f  %-14s %s, %s %.2f%s\n", (w.t.from - start)*1e3, (w.t.to - start)*1e3, w.gap*1e3, w.unit, w.t.name.c_str(), w.t.scheduled ? "sent" : "looked at", (w.t.ready - start)*1e3,
                    w.t.scheduled ? (", scheduled " + std::to_string((w.t.scheduled - start)*1e3)).c_str() : "");
        }
        if (model.trace_pieces) {
            std::map<std::string, std::map<std::string, double>> table;
            std::map<std::string, double> sums;
            for (const auto & [name, t] : model.steps) {
                const auto at = name.find('|');
                const std::string part = at == std::string::npos ? "-" : name.substr(0, at), step = at == std::string::npos ? name : name.substr(at + 1);
                table[step][part] += t.first; sums[part] += t.first;
            }
            printf("GPU ms of each step alone\n%-44s", "piece, layers");
            double whole = 0;
            for (const auto & [part, t] : sums) { printf("%9s", part.c_str()); whole += t; }
            printf("%9s\n", "all");
            for (const auto & [step, parts] : table) {
                double all = 0;
                printf("%-44s", step.c_str());
                for (const auto & [part, unused] : sums) { const auto t = parts.find(part); const double ms = t == parts.end() ? 0 : t->second*1e3; all += ms; printf("%9.1f", ms); }
                printf("%9.1f\n", all);
            }
            printf("%-44s", "together");
            for (const auto & [part, t] : sums) printf("%9.1f", t*1e3);
            printf("%9.1f\n", whole*1e3);
            return good ? 0 : 1;
        }
        std::vector<std::pair<double, std::string>> by;
        for (const auto & [name, t] : model.steps) by.push_back({t.first, name});
        std::sort(by.rbegin(), by.rend());
        for (const auto & [t, name] : by) printf("  %-22s %8.1f ms in %d steps\n", name.c_str(), t*1e3, model.steps[name].second);
    }
    return good ? 0 : 1;
} }
