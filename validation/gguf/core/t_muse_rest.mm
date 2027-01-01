// Why a Muse prompt takes longer after a rest: what each unit of the chip loses, and what helps. t_muse_rest MODEL KERNELS FILE.nll TOKENS RUNS SECONDS [ARM...]
// FILE.nll comes from muse_nll.cpp, its first piece gives the tokens. CORE_MODELS: folder of Core ML models. CORE_KEEP=seconds: weights held ready, see resident.h
// Every prompt comes behind another one of the same length. Arms, in turns:  warm: at once.  rest: after SECONDS.  gpu: after them too, but the GPU gets 100 ms of other work just before.
// cores: two processor threads are busy for 100 ms before.  both: both.  late: the GPU's other work, 30 ms of it, begins together with the prompt.  pieces-ARM: the GPU alone in short pieces
// wake: the GPU's 30 ms and a tiny product for each of the other units begin together with the prompt. wake-100: 100 ms before it.  beat-N: the GPU gets 0.1 ms of work every N ms of the rest.
// beatall-N: the other units their tiny products too. For every arm with a rest: watts while it lasts, from macOS's own counters (IOReport), of the processor, the GPU, the Neural Engine and the memory
// fill-N: after the rest, and while the prompt runs a second queue keeps 64 threads of the GPU busy, in jobs of N microseconds. spin: two processor threads run along instead. fill-N-spin: both
// load-N: N threads as another program would have them are busy from the beginning of the rest until the prompt is read
// quick: the thread that reads the prompt and sends the GPU's work is as urgent as the lanes' threads.  ARM@warm: the same without a rest
// Every run says what the system did with memory meanwhile, and where its time went if it took long. REST_TIMES=PREFIX: each run's jobs with their times go to PREFIX-ARM-RUN, for t_muse_rest.py
// plain-S, renew-S: after S seconds instead of SECONDS, without and with asking for the weights again twice a second, see resident.h. At the end what one such call costs
// Times of the long way: start: from the call to the first work on the GPU. Then each unit's work in layers 0 to 3, 4 to 15 and the others, against the arm `warm`
#include "../../../metalport/gguf/core/model.h"
#include "../../../metalport/gguf/core/muse/long.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dlfcn.h>
#include <mach/mach.h>
#include <map>
#include <pthread/qos.h>
#include <sys/resource.h>
#include <thread>
#include <time.h>
#include <unistd.h>

static double now() { return double(clock_gettime_nsec_np(CLOCK_UPTIME_RAW))*1e-9; }

// macOS's energy counters, without admin rights. Nothing where they are missing
struct Energy {
    CFDictionaryRef (*find)(CFStringRef, CFStringRef, uint64_t, uint64_t, uint64_t); CFTypeRef (*subscribe)(void *, CFMutableDictionaryRef, CFMutableDictionaryRef *, uint64_t, CFTypeRef);
    CFDictionaryRef (*sample)(CFTypeRef, CFMutableDictionaryRef, CFTypeRef), (*delta)(CFDictionaryRef, CFDictionaryRef, CFTypeRef); CFStringRef (*name)(CFDictionaryRef), (*unit)(CFDictionaryRef); int64_t (*value)(CFDictionaryRef, int);
    CFTypeRef all = nullptr; CFMutableDictionaryRef channels = nullptr;
    Energy() {
        void * lib = dlopen("/usr/lib/libIOReport.dylib", RTLD_NOW);
        const auto take = [&](auto & f, const char * n) { f = lib ? (std::remove_reference_t<decltype(f)>) dlsym(lib, n) : nullptr; return f != nullptr; };
        if (!(int(take(find, "IOReportCopyChannelsInGroup")) & int(take(subscribe, "IOReportCreateSubscription")) & int(take(sample, "IOReportCreateSamples")) & int(take(delta, "IOReportCreateSamplesDelta"))
            & int(take(name, "IOReportChannelGetChannelName")) & int(take(unit, "IOReportChannelGetUnitLabel")) & int(take(value, "IOReportSimpleGetIntegerValue")))) return;
        CFDictionaryRef some = find(CFSTR("Energy Model"), nullptr, 0, 0, 0);
        if (some) all = subscribe(nullptr, CFDictionaryCreateMutableCopy(nullptr, 0, some), &channels, 0, nullptr);
    }
    CFDictionaryRef read() const { return all ? sample(all, channels, nullptr) : nullptr; }
    std::map<std::string, double> watts(CFDictionaryRef a, CFDictionaryRef b, double seconds) const {
        std::map<std::string, double> out;
        if (!a || !b) return out;
        CFDictionaryRef d = delta(a, b, nullptr);
        for (NSDictionary * one in ((__bridge NSDictionary *) d)[@"IOReportChannels"]) {
            CFDictionaryRef c = (__bridge CFDictionaryRef) one;
            const std::string n = ((__bridge NSString *) name(c)).UTF8String, u = [((__bridge NSString *) unit(c)) stringByTrimmingCharactersInSet:NSCharacterSet.whitespaceCharacterSet].UTF8String;
            const char * kind = n == "CPU Energy" ? "processor" : n == "GPU Energy" ? "GPU" : n.rfind("ANE", 0) == 0 ? "Neural Engine" : n.rfind("DRAM", 0) == 0 ? "memory" : nullptr;
            if (kind) out[kind] += double(value(c, 0))*(u == "nJ" ? 1e-9 : u == "uJ" ? 1e-6 : 1e-3)/seconds;
        }
        CFRelease(d);
        return out;
    }
};

int main(int argc, char ** argv) { @autoreleasepool {
    if (argc < 7) return 2;
    setvbuf(stdout, nullptr, _IOLBF, 0);
    setenv("CORE_LONG", "1", 1);
    FILE * f = fopen(argv[3], "rb");
    int head[3];
    if (!f || fread(head, 4, 3, f) != 3) { printf("no tokens\n"); return 1; }
    std::vector<int32_t> ids(size_t(head[0]), 0);
    const int n = atoi(argv[4]), runs = atoi(argv[5]);
    const double usual = atof(argv[6]);
    if (fread(ids.data(), 4, ids.size(), f) != ids.size() || n < 2 || n > head[0] || runs < 1) { printf("no tokens\n"); return 1; }
    fclose(f);
    core::Engine engine({argv[2]});
    const auto whole = core::open_model(engine, argv[1], 4096, false);
    auto * model = muse::long_of(*whole);
    if (!model) { printf("this model has no long prompts here\n"); return 1; }
    const auto chat = whole->chat();

    // Other work for the GPU: products in registers, no memory. The number of steps for 1 ms is measured below
    NSError * error = nil;
    id<MTLDevice> device = engine.chip.device;
    id<MTLLibrary> library = [device newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal;\nkernel void busy(constant uint & n [[buffer(0)]], device float * o [[buffer(1)]], uint i [[thread_position_in_grid]]) { float4 v = float4(i, 1, 2, 3); for (uint k = 0; k < n; ++k) v = fma(v, 0.999f, v.yzwx*0.001f); if (v.x == 12345.f) o[0] = v.y; }" options:nil error:&error];
    core::need(library != nil, "the small kernel");
    id<MTLComputePipelineState> state = [device newComputePipelineStateWithFunction:[library newFunctionWithName:@"busy"] error:&error];
    id<MTLBuffer> nothing = [device newBufferWithLength:16 options:MTLResourceStorageModeShared];
    id<MTLCommandQueue> other = [device newCommandQueue];
    const auto send = [&](uint32_t steps, NSUInteger threads = 65536) {
        id<MTLCommandBuffer> b = [other commandBuffer];
        id<MTLComputeCommandEncoder> e = [b computeCommandEncoder];
        [e setComputePipelineState:state]; [e setBytes:&steps length:4 atIndex:0]; [e setBuffer:nothing offset:0 atIndex:1];
        [e dispatchThreads:MTLSizeMake(threads, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [e endEncoding]; [b commit];
        return b;
    };
    uint32_t steps = 1000;
    for (int i = 0; i < 20; ++i) { id<MTLCommandBuffer> b = send(steps); [b waitUntilCompleted]; const double ms = (b.GPUEndTime - b.GPUStartTime)*1e3; steps = uint32_t(std::clamp(steps/std::max(ms, 1e-3), 10.0, 1e7)); }
    printf("%d tokens, %.0f s of rest, weights held ready for %.0f s. Other work: %u steps for 1 ms\n", n, usual, core::Resident::keep(), steps);

    uint32_t few = 1000;            // steps for 1 ms of 64 threads
    for (int i = 0; i < 20; ++i) { id<MTLCommandBuffer> b = send(few, 64); [b waitUntilCompleted]; const double ms = (b.GPUEndTime - b.GPUStartTime)*1e3; few = uint32_t(std::clamp(few/std::max(ms, 1e-3), 10.0, 1e8)); }
    struct Memory { uint64_t disk, packed, opened, faults; };      // pages of the whole Mac: read from the disk, compressed, opened again. And this program's faults
    const auto memory = [] {
        vm_statistics64_data_t v = {}; mach_msg_type_number_t size = HOST_VM_INFO64_COUNT; host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t) &v, &size);
        rusage u = {}; getrusage(RUSAGE_SELF, &u);
        return Memory{v.pageins, v.compressions, v.decompressions, uint64_t(u.ru_minflt + u.ru_majflt)};
    };
    const Energy energy;
    struct Arm { std::string name; std::map<std::string, double> watts; std::vector<double> ms, start; std::vector<std::array<std::array<double, 3>, 4>> parts; };    // parts: [GPU, Neural Engine, processor, whole][layers]
    std::vector<Arm> arms;
    for (int a = 7; a < argc; ++a) arms.push_back({argv[a], {}, {}, {}, {}});
    if (arms.empty()) for (const char * name : {"warm", "rest", "gpu", "cores", "both", "late"}) arms.push_back({name, {}, {}, {}, {}});
    for (int r = -1; r < runs; ++r) for (auto & arm : arms) @autoreleasepool {
        const bool pieces = arm.name.rfind("pieces-", 0) == 0;
        std::string how = pieces ? arm.name.substr(7) : arm.name;
        const bool at_once = how == "warm" || how.ends_with("@warm");
        how = how.substr(0, how.find('@'));
        const bool plain = how.rfind("plain-", 0) == 0, own = plain || how.rfind("renew-", 0) == 0;
        const double seconds = own ? atof(how.c_str() + 6) : usual;
        engine.ready->renew(!plain);
        setenv("CORE_LONG", pieces ? "1000000" : "1", 1);
        chat->forget();
        whole->read(*chat, ids.data(), n);
        std::atomic<bool> through{false};
        std::vector<std::thread> along;
        if (how.rfind("load-", 0) == 0) for (int i = 0; i < atoi(how.c_str() + 5); ++i) along.emplace_back([&] { while (!through) {} });
        if (!at_once && r >= 0) @autoreleasepool {
            CFDictionaryRef before = energy.read();
            const double began = now(), until = began + seconds;
            const int beat = how.rfind("beat-", 0) == 0 ? atoi(how.c_str() + 5) : how.rfind("beatall-", 0) == 0 ? atoi(how.c_str() + 8) : 0;
            if (beat) for (double at = began + beat*1e-3; at < until; at += beat*1e-3) {
                usleep(useconds_t(std::max(0.0, at - now())*1e6));
                send(steps/10);
                if (how[4] == 'a') model->wake();
            }
            usleep(useconds_t(std::max(0.0, until - now())*1e6));
            CFDictionaryRef after = energy.read();
            for (const auto & [unit, w] : energy.watts(before, after, now() - began)) arm.watts[unit] += w/runs;
            if (before) CFRelease(before);
            if (after) CFRelease(after);
        }
        if (how == "wake-100") { for (int i = 0; i < 30; ++i) send(steps); model->wake(); usleep(100000); }
        const bool gpu = how == "gpu" || how == "both", cores = how == "cores" || how == "both";
        if (gpu || cores) {
            const double until = now() + 0.1;
            const auto spin = [&] { pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0); while (now() < until) {} };
            std::vector<std::thread> busy;
            if (cores) for (int i = 0; i < 2; ++i) busy.emplace_back(spin);
            if (gpu) { id<MTLCommandBuffer> last; while (now() < until) { send(4*steps); last = send(4*steps); [last waitUntilCompleted]; } }
            for (auto & t : busy) t.join();
        }
        chat->forget();
        if (how.rfind("fill-", 0) == 0) {
            const uint32_t size = std::max(1u, uint32_t(few*atof(how.c_str() + 5)*1e-3));
            along.emplace_back([&, size] { while (!through) @autoreleasepool { for (int i = 0; i < 3; ++i) send(size, 64); [send(size, 64) waitUntilCompleted]; } });
        }
        if (how.ends_with("spin")) for (int i = 0; i < 2; ++i) along.emplace_back([&] { pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0); while (!through) {} });
        const qos_class_t before = qos_class_self();
        if (how == "quick") pthread_set_qos_class_self_np(QOS_CLASS_USER_INTERACTIVE, 0);
        const Memory start = memory();
        const double from = now();
        if (how == "wake") model->wake();
        if (how == "late" || how == "wake") for (int i = 0; i < 30; ++i) send(steps);
        whole->read(*chat, ids.data(), n);
        const double to = now();
        const Memory end = memory();
        if (how == "quick") pthread_set_qos_class_self_np(before == QOS_CLASS_UNSPECIFIED ? QOS_CLASS_DEFAULT : before, 0);
        through = true;
        for (auto & t : along) t.join();
        if (r < 0) continue;            // the first round makes the memory
        arm.ms.push_back((to - from)*1e3);
        printf("  run %d %s %.0f ms, pages: %llu from the disk, %llu compressed, %llu opened again, %llu faults here\n", r + 1, arm.name.c_str(), arm.ms.back(), end.disk - start.disk, end.packed - start.packed, end.opened - start.opened, end.faults - start.faults);
        if (pieces) continue;           // the way of short prompts keeps no times
        const auto & g = model->graphics_times;
        if (g.empty()) { printf("no times\n"); return 1; }
        const std::vector<core::Lane::Time> * all[3] = {&g, &model->neural.times, &model->cores.times};
        if (const char * prefix = getenv("REST_TIMES")) if (FILE * o = fopen((std::string(prefix) + "-" + arm.name + "-" + std::to_string(r + 1)).c_str(), "w")) {
            for (int u = 0; u < 3; ++u) for (const auto & t : *all[u]) fprintf(o, "%d %.3f %.3f %.3f %.3f %s\n", u, (t.ready - from)*1e3, t.scheduled ? (t.scheduled - from)*1e3 : 0, (t.from - from)*1e3, (t.to - from)*1e3, t.name.c_str());
            fclose(o);
        }
        if (to - from > 1) {            // the longest jobs, and the longest times in which a unit did nothing
            const char * units[3] = {"GPU", "Neural Engine", "processor"};
            for (int u = 0; u < 3; ++u) {
                std::vector<std::array<double, 3>> long_ones;      // length, when, job or not
                double last = from;
                for (const auto & t : *all[u]) { long_ones.push_back({(t.to - t.from)*1e3, (t.from - from)*1e3, 1}); long_ones.push_back({(t.from - last)*1e3, (last - from)*1e3, 0}); last = std::max(last, t.to); }
                std::sort(long_ones.rbegin(), long_ones.rend());
                printf("    %-14s", units[u]);
                for (size_t k = 0; k < std::min<size_t>(4, long_ones.size()); ++k) printf("  %s %.0f ms at %.0f", long_ones[k][2] ? "a job of" : "nothing for", long_ones[k][0], long_ones[k][1]);
                printf("\n");
            }
        }
        arm.start.push_back((g.front().from - from)*1e3);
        arm.parts.push_back({});
        auto & parts = arm.parts.back();
        const std::vector<core::Lane::Time> * lists[3] = {&g, &model->neural.times, &model->cores.times};
        for (size_t u = 0; u < 3; ++u) {
            std::vector<double> took;
            for (const auto & t : *lists[u]) if (t.name != "wake") took.push_back((t.to - t.from)*1e3);
            for (size_t i = 0; i < took.size(); ++i) { const size_t layer = i*size_t(muse::LAYERS)/took.size(); parts[u][layer < 4 ? 0 : layer < 16 ? 1 : 2] += took[i]; }     // as many jobs for every layer
        }
        const double at[4] = {from, g[g.size()*4/size_t(muse::LAYERS)].from, g[g.size()*16/size_t(muse::LAYERS)].from, to};
        for (size_t i = 0; i < 3; ++i) parts[3][i] = (at[i + 1] - at[i])*1e3;
    }
    const auto middle = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v.empty() ? 0 : v[v.size()/2]; };
    const Arm * warm = nullptr;
    for (const auto & a : arms) if (a.name == "warm") warm = &a;
    for (const auto & a : arms) {
        printf("%-13s first %6.0f ms, middle %6.0f ms (", a.name.c_str(), a.ms.empty() ? 0 : a.ms.front(), middle(a.ms));
        for (const double x : a.ms) printf(" %.0f", x);
        printf(" )");
        if (!a.watts.empty()) { printf("  resting:"); for (const auto & [unit, w] : a.watts) printf(" %s %.3f W", unit.c_str(), w); }
        if (!a.parts.empty()) {
            printf("  start %.1f ms", middle(a.start));
            const char * names[4] = {"whole", "GPU", "Neural Engine", "processor"};
            for (size_t u = 0; u < 4; ++u) {
                printf("\n      %-14s", names[u]);
                for (size_t i = 0; i < 3; ++i) {
                    const auto of = [&](const Arm & x) { std::vector<double> v; for (const auto & p : x.parts) v.push_back(p[(u + 3)%4][i]); return middle(v); };
                    printf("  %s %7.1f ms", i == 0 ? "layers 0 to 3" : i == 1 ? "4 to 15" : "16 to 51", of(a));
                    if (warm && warm != &a && of(*warm) > 0) printf(" (x%.2f)", of(a)/of(*warm));
                }
            }
        }
        printf("\n");
    }
    const auto cost = engine.ready->cost();
    if (cost.times) printf("asking for the weights again: %llu times, each %.3f ms of processor time, done after %.3f ms\n", cost.times, double(cost.processor)/double(cost.times)*1e-6, double(cost.whole)/double(cost.times)*1e-6);
    return 0;
} }
