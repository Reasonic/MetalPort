// Where does the time of a whole prompt go? Works with any library of this llama.cpp version, without changing it.
// usage: t_muse_trace MODEL.gguf TOKENS [WHOLE_RUNS]
// The program sees every command buffer when it is committed and asks Metal for its GPU start and end times.
//   whole   the prompt as usual: wall time, time in which the GPU worked, and the gaps. Repeated, so that a slowdown shows.
//   split   every operation in command buffers of its own: its GPU time by kind, and the same kind in early and late layers.
//           Neighbouring operations are not merged or run side by side here, so the sum can be larger than the whole run.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <objc/runtime.h>
#include "ggml-backend.h"
#include "llama.h"
#include <algorithm>
#include <atomic>
#include <cstdio>
#include <map>
#include <mutex>
#include <random>
#include <string>
#include <vector>

static std::mutex guard;
static std::vector<std::pair<double, double>> spans;
static std::atomic<int> open_buffers{0};
static IMP commit_before;
static void commit(id<MTLCommandBuffer> self, SEL name) {
    ++open_buffers;
    [self addCompletedHandler:^(id<MTLCommandBuffer> b) { { std::lock_guard<std::mutex> l(guard); spans.push_back({b.GPUStartTime, b.GPUEndTime}); } --open_buffers; }];
    ((void (*)(id, SEL)) commit_before)(self, name);
}
static std::vector<std::pair<double, double>> take() {      // all spans since the last call, after their handlers have run
    while (open_buffers) usleep(20);
    std::lock_guard<std::mutex> l(guard);
    std::vector<std::pair<double, double>> r; r.swap(spans); std::sort(r.begin(), r.end()); return r;
}
static double busy(const std::vector<std::pair<double, double>> & s) { double sum = 0, end = 0; for (auto & p : s) { if (p.second > end) sum += p.second - std::max(p.first, end); end = std::max(end, p.second); } return sum; }
static double now() { return NSProcessInfo.processInfo.systemUptime; }

struct Kind { double ms = 0, early = 0, late = 0, products = 0; int count = 0, n_early = 0, n_late = 0; };
struct State { bool on = false; std::map<std::string, Kind> kinds; int layers = 0; };
static bool watch(ggml_tensor * t, bool ask, void * data) {
    auto & s = *(State *) data;
    if (!s.on) return false;
    if (ask) return t->op != GGML_OP_NONE && t->op != GGML_OP_VIEW && t->op != GGML_OP_RESHAPE && t->op != GGML_OP_PERMUTE && t->op != GGML_OP_TRANSPOSE;
    std::string name = t->name; int layer = -1;
    const size_t dash = name.rfind('-');
    if (dash != std::string::npos && dash + 1 < name.size() && isdigit(name[dash + 1])) { layer = atoi(name.c_str() + dash + 1); name.resize(dash); }
    const size_t digit = name.find_first_of("0123456789");
    if (layer < 0 && digit != std::string::npos) name.resize(digit);        // node_123, cache_k_l12 and the like
    char text[160];
    snprintf(text, sizeof(text), "%-14s %-22s %-6s", ggml_op_desc(t), name.c_str(), t->src[0] ? ggml_type_name(t->src[0]->type) : "");
    Kind & k = s.kinds[text]; const double ms = busy(take())*1e3;
    k.ms += ms; k.count++;
    if (t->op == GGML_OP_MUL_MAT) k.products += double(t->src[0]->ne[0])*ggml_nelements(t);
    if (layer >= 0 && layer < s.layers/4) { k.early += ms; k.n_early++; }
    if (layer >= s.layers - s.layers/4 - 1 && layer < s.layers - 1) { k.late += ms; k.n_late++; }       // the last layer is smaller
    return true;
}

int main(int argc, char ** argv) { @autoreleasepool {
    if (argc < 3) return 2;
    const int tokens = atoi(argv[2]), runs = argc > 3 ? atoi(argv[3]) : 3;
    id<MTLDevice> d = MTLCreateSystemDefaultDevice();
    Method m = class_getInstanceMethod(object_getClass([[d newCommandQueue] commandBuffer]), @selector(commit));
    commit_before = method_setImplementation(m, (IMP) commit);
    llama_log_set([](ggml_log_level level, const char * text, void *) { if (level >= GGML_LOG_LEVEL_ERROR) fputs(text, stderr); }, nullptr);
    ggml_backend_load_all();
    auto mp = llama_model_default_params(); mp.n_gpu_layers = 99;
    llama_model * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    State state; state.layers = llama_model_n_layer(model);
    auto cp = llama_context_default_params();
    cp.n_ctx = tokens + 64; cp.n_batch = cp.n_ubatch = 2048; cp.n_threads = cp.n_threads_batch = 4; cp.flash_attn_type = LLAMA_FLASH_ATTN_TYPE_ENABLED;
    // The scheduler works in another way as soon as it has a callback, so the whole runs use a context without one.
    std::mt19937 rng(5); std::vector<llama_token> ids(tokens); for (auto & t : ids) t = 1000 + rng()%100000;
    auto run = [&](llama_context * c) {
        llama_memory_clear(llama_get_memory(c), true); llama_synchronize(c); take();
        const double t = now();
        for (int at = 0; at < tokens; at += 2048) if (llama_decode(c, llama_batch_get_one(ids.data() + at, std::min(2048, tokens - at)))) { puts("decode failed"); exit(1); }
        llama_synchronize(c); return (now() - t)*1e3;
    };
    llama_context * c = llama_init_from_model(model, cp); if (!c) return 1;
    printf("%d tokens, %d layers, thermal state %ld, low power mode %d\n", tokens, state.layers, long(NSProcessInfo.processInfo.thermalState), NSProcessInfo.processInfo.lowPowerModeEnabled);
    for (int r = 0; r < runs; ++r) {
        const double wall = run(c); auto s = take(); const double gpu = busy(s)*1e3, from = s.front().first; double to = 0; for (auto & p : s) to = std::max(to, p.second);
        printf("whole %d: wall %.0f ms (%.0f tokens/s), GPU busy %.0f ms, from its first to its last command %.0f ms, %zu command buffers\n", r + 1, wall, tokens*1e3/wall, gpu, (to - from)*1e3, s.size());
        fflush(stdout);
    }
    llama_free(c);
    cp.cb_eval = watch; cp.cb_eval_user_data = &state;
    c = llama_init_from_model(model, cp); if (!c) return 1;
    run(c); take(); state.on = true;      // the first run only builds the pipelines
    const double wall = run(c);
    double sum = 0; std::vector<std::pair<std::string, Kind>> list(state.kinds.begin(), state.kinds.end());
    for (auto & k : list) sum += k.second.ms;
    std::sort(list.begin(), list.end(), [](auto & a, auto & b) { return a.second.ms > b.second.ms; });
    printf("split: wall %.0f ms, sum of the GPU times %.0f ms, thermal state %ld\n", wall, sum, long(NSProcessInfo.processInfo.thermalState));
    for (auto & k : list) if (k.second.ms > sum*0.001) {
        printf("  %s %7.0f ms %5.1f%%  %5d x %6.2f ms", k.first.c_str(), k.second.ms, 100*k.second.ms/sum, k.second.count, k.second.ms/k.second.count);
        if (k.second.products) printf("  %5.2f T products/s", k.second.products/k.second.ms/1e9);
        if (k.second.n_early && k.second.n_late) printf("  early layers %.2f, late %.2f ms", k.second.early/k.second.n_early, k.second.late/k.second.n_late);
        puts("");
    }
    llama_free(c); llama_model_free(model);
} }
