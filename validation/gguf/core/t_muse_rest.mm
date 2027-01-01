// Why a Muse prompt takes longer after a rest: what each unit of the chip loses, and what helps. t_muse_rest MODEL KERNELS FILE.nll TOKENS RUNS SECONDS [ARM...]
// FILE.nll comes from muse_nll.cpp, its first piece gives the tokens. CORE_MODELS: folder of Core ML models. CORE_KEEP=seconds: weights held ready, see resident.h
// Every prompt comes behind another one of the same length. Arms, in turns:  warm: at once.  rest: after SECONDS.  gpu: after them too, but the GPU gets 100 ms of other work just before.
// cores: two processor threads are busy for 100 ms before.  both: both.  late: the GPU's other work, 30 ms of it, begins together with the prompt.  pieces-ARM: the GPU alone in short pieces
// Times of the long way: start: from the call to the first work on the GPU. Then each unit's work in layers 0 to 3, 4 to 15 and the others, against the arm `warm`
#include "../../../metalport/gguf/core/model.h"
#include "../../../metalport/gguf/core/muse/long.h"
#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <pthread/qos.h>
#include <thread>
#include <time.h>
#include <unistd.h>

static double now() { return double(clock_gettime_nsec_np(CLOCK_UPTIME_RAW))*1e-9; }

int main(int argc, char ** argv) { @autoreleasepool {
    if (argc < 7) return 2;
    setvbuf(stdout, nullptr, _IOLBF, 0);
    setenv("CORE_LONG", "1", 1);
    FILE * f = fopen(argv[3], "rb");
    int head[3];
    if (!f || fread(head, 4, 3, f) != 3) { printf("no tokens\n"); return 1; }
    std::vector<int32_t> ids(size_t(head[0]), 0);
    const int n = atoi(argv[4]), runs = atoi(argv[5]);
    const double seconds = atof(argv[6]);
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
    const auto send = [&](uint32_t steps) {
        id<MTLCommandBuffer> b = [other commandBuffer];
        id<MTLComputeCommandEncoder> e = [b computeCommandEncoder];
        [e setComputePipelineState:state]; [e setBytes:&steps length:4 atIndex:0]; [e setBuffer:nothing offset:0 atIndex:1];
        [e dispatchThreads:MTLSizeMake(65536, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        [e endEncoding]; [b commit];
        return b;
    };
    uint32_t steps = 1000;
    for (int i = 0; i < 20; ++i) { id<MTLCommandBuffer> b = send(steps); [b waitUntilCompleted]; const double ms = (b.GPUEndTime - b.GPUStartTime)*1e3; steps = uint32_t(std::clamp(steps/std::max(ms, 1e-3), 10.0, 1e7)); }
    printf("%d tokens, %.0f s of rest, weights held ready for %.0f s. Other work: %u steps for 1 ms\n", n, seconds, core::Resident::keep(), steps);

    struct Arm { std::string name; std::vector<double> ms, start; std::vector<std::array<std::array<double, 3>, 4>> parts; };    // parts: [GPU, Neural Engine, processor, whole][layers]
    std::vector<Arm> arms;
    for (int a = 7; a < argc; ++a) arms.push_back({argv[a], {}, {}, {}});
    if (arms.empty()) for (const char * name : {"warm", "rest", "gpu", "cores", "both", "late"}) arms.push_back({name, {}, {}, {}});
    for (int r = -1; r < runs; ++r) for (auto & arm : arms) @autoreleasepool {
        const bool pieces = arm.name.rfind("pieces-", 0) == 0;
        const std::string how = pieces ? arm.name.substr(7) : arm.name;
        setenv("CORE_LONG", pieces ? "1000000" : "1", 1);
        chat->forget();
        whole->read(*chat, ids.data(), n);
        if (how != "warm" && r >= 0) usleep(useconds_t(seconds*1e6));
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
        const double from = now();
        if (how == "late") for (int i = 0; i < 30; ++i) send(steps);
        whole->read(*chat, ids.data(), n);
        const double to = now();
        if (r < 0) continue;            // the first round makes the memory
        arm.ms.push_back((to - from)*1e3);
        if (pieces) continue;
        const auto & g = model->graphics_times;
        if (g.empty()) { printf("no times\n"); return 1; }
        arm.start.push_back((g.front().from - from)*1e3);
        arm.parts.push_back({});
        auto & parts = arm.parts.back();
        const std::vector<core::Lane::Time> * lists[3] = {&g, &model->neural.times, &model->cores.times};
        for (size_t u = 0; u < 3; ++u) for (size_t i = 0; i < lists[u]->size(); ++i) {       // as many jobs for every layer
            const size_t layer = i*size_t(muse::LAYERS)/lists[u]->size();
            parts[u][layer < 4 ? 0 : layer < 16 ? 1 : 2] += ((*lists[u])[i].to - (*lists[u])[i].from)*1e3;
        }
        const double at[4] = {from, g[g.size()*4/size_t(muse::LAYERS)].from, g[g.size()*16/size_t(muse::LAYERS)].from, to};
        for (size_t i = 0; i < 3; ++i) parts[3][i] = (at[i + 1] - at[i])*1e3;
    }
    const auto middle = [](std::vector<double> v) { std::sort(v.begin(), v.end()); return v.empty() ? 0 : v[v.size()/2]; };
    const Arm * warm = nullptr;
    for (const auto & a : arms) if (a.name == "warm") warm = &a;
    for (const auto & a : arms) {
        printf("%-13s %6.0f ms (", a.name.c_str(), middle(a.ms));
        for (const double x : a.ms) printf(" %.0f", x);
        printf(" )");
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
    return 0;
} }
