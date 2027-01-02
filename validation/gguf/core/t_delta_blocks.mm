// t_delta_blocks CORE_FOLDER: Qwen4's delta net, the step that puts a piece's tokens into the state. Eight at once (delta_piece_plan and delta_piece_blocks) and one after the other (delta_piece_state), both
// against the same calculation on the processor in FP64, with random keys, values and gates. And how long both take. No model is needed.
#include "../../../metalport/gguf/core/engine.h"
#include "../../../metalport/gguf/core/core.h"
#include <cmath>
#include <cstdio>
#include <random>

using namespace core;
constexpr int HEAD = 128, KEYS = 16, VALUES = 32, PLAN = 144, OLD = 2;
static std::mt19937 dice(5);
static float * in(id<MTLBuffer> b) { return (float *) b.contents; }
static void add(double * s, const float * k, const float * v, double decay, double beta) {
    for (int i = 0; i < HEAD; ++i) {
        double * r = s + i*HEAD, sum = 0;
        for (int j = 0; j < HEAD; ++j) { r[j] *= decay; sum += r[j]*k[j]; }
        const double d = (v[i] - sum)*beta;
        for (int j = 0; j < HEAD; ++j) r[j] += d*k[j];
    }
}

int main(int argc, char ** argv) { @autoreleasepool {
    setvbuf(stdout, nullptr, _IOLBF, 0);
    if (argc < 2) { puts("usage: t_delta_blocks CORE_FOLDER"); return 2; }
    Engine engine({argv[1]});
    id<MTLCommandQueue> queue = [engine.chip.device newCommandQueue];
    std::normal_distribution<float> bell(0, 1);
    std::uniform_real_distribution<float> even(0, 1);
    const auto room = [&](size_t values) { return engine.room(values*4); };
    const auto units = [&](float * to, int n) {         // rows of length 1
        for (int i = 0; i < n; ++i, to += HEAD) { double sum = 0; for (int j = 0; j < HEAD; ++j) { to[j] = bell(dice); sum += to[j]*to[j]; } for (int j = 0; j < HEAD; ++j) to[j] /= float(std::sqrt(sum)); }
    };
    bool bad = false;
    for (const auto & [rows, kept] : std::vector<std::pair<int, int>>{{512, 0}, {512, 16}, {256, 5}, {64, 8}, {45, 9}, {17, 1}, {24, 0}}) {
        const int full = (rows + 15)/16*16, sets = (rows + 7)/8;
        const size_t state_size = size_t(VALUES)*HEAD*HEAD, k_size = size_t(full)*KEYS*HEAD, v_size = size_t(full)*VALUES*HEAD;
        id<MTLBuffer> check = room(64), before = room(state_size), old_keys = room(size_t(ROWS)*KEYS*HEAD), old_values = room(size_t(ROWS)*VALUES*HEAD), old_gates = room(size_t(2)*ROWS*VALUES);
        id<MTLBuffer> queries = room(k_size), keys = room(k_size), values = room(v_size), gates = room(size_t(full)*VALUES*2), plans = room(size_t(OLD + sets)*VALUES*PLAN);
        const std::vector<id<MTLBuffer>> after = {room(state_size), room(state_size)}, sums = {room(v_size), room(v_size)};
        *(Check *) check.contents = {uint32_t(rows), 0, 0, uint32_t(kept), 0, 0, 0, 0};
        for (size_t i = 0; i < state_size; ++i) in(before)[i] = 0.3f*bell(dice);
        units(in(queries), rows*KEYS); units(in(keys), rows*KEYS); units(in(old_keys), ROWS*KEYS);
        for (int t = 3; t < rows; t += 3) std::copy_n(in(keys) + (t - 1)*KEYS*HEAD, KEYS*HEAD, in(keys) + t*KEYS*HEAD);           // texts repeat themselves, so some keys are the same
        for (int i = 0; i < rows*VALUES*HEAD; ++i) in(values)[i] = bell(dice);
        for (int i = 0; i < ROWS*VALUES*HEAD; ++i) in(old_values)[i] = bell(dice);
        for (int i = 0; i < rows*VALUES; ++i) { in(gates)[2*i] = i%5 ? 1 - 0.1f*even(dice)*even(dice) : even(dice); in(gates)[2*i + 1] = even(dice); }
        for (int i = 0; i < ROWS*VALUES; ++i) { in(old_gates)[i] = 1 - 0.1f*even(dice); in(old_gates)[ROWS*VALUES + i] = even(dice); }
        // the processor, in FP64
        std::vector<double> state(in(before), in(before) + state_size), out(size_t(rows)*VALUES*HEAD);
        double * all_states = state.data(), * all_out = out.data();
        const int ends = rows, olds = kept;
        dispatch_apply(VALUES, DISPATCH_APPLY_AUTO, ^(size_t h) {
            double * s = all_states + h*HEAD*HEAD;
            const size_t k = h%KEYS;
            for (size_t t = 0; t < size_t(olds); ++t) add(s, in(old_keys) + (t*KEYS + k)*HEAD, in(old_values) + (t*VALUES + h)*HEAD, in(old_gates)[t*VALUES + h], in(old_gates)[(ROWS + t)*VALUES + h]);
            for (size_t t = 0; t < size_t(ends); ++t) {
                add(s, in(keys) + (t*KEYS + k)*HEAD, in(values) + (t*VALUES + h)*HEAD, in(gates)[2*(t*VALUES + h)], in(gates)[2*(t*VALUES + h) + 1]);
                const float * q = in(queries) + (t*KEYS + k)*HEAD;
                for (size_t i = 0; i < HEAD; ++i) { double sum = 0; for (size_t j = 0; j < HEAD; ++j) sum += s[i*HEAD + j]*q[j]; all_out[(t*VALUES + h)*HEAD + i] = sum/std::sqrt(double(HEAD)); }
            }
        });
        double ms[2] = {1e9, 1e9};
        for (int turn = 0; turn < 6; ++turn) for (size_t way = 0; way < 2; ++way) {
            constexpr int TIMES = 10;
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            const auto step = [&](const char * name, const std::vector<id<MTLBuffer>> & list, size_t x, size_t y) {
                [e setComputePipelineState:engine.pipeline(name, WIDEST)];
                for (size_t i = 0; i < list.size(); ++i) [e setBuffer:list[i] offset:0 atIndex:i];
                [e dispatchThreadgroups:MTLSizeMake(x, y, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
                [e memoryBarrierWithScope:MTLBarrierScopeBuffers];          // the engine's memory has no tracking
            };
            for (int i = 0; i < TIMES; ++i) {
                if (way) {
                    step("delta_piece_plan", {check, old_keys, old_gates, queries, keys, gates, plans}, KEYS, size_t(OLD + sets));
                    step("delta_piece_blocks", {check, before, after[1], old_keys, old_values, queries, keys, values, plans, sums[1]}, HEAD/8, VALUES);
                } else step("delta_piece_state", {check, before, after[0], old_keys, old_values, old_gates, queries, keys, values, gates, sums[0]}, HEAD/4, VALUES);
            }
            [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
            if (cb.error) { printf("the chip stopped: %s\n", cb.error.localizedDescription.UTF8String); return 1; }
            ms[way] = std::min(ms[way], (cb.GPUEndTime - cb.GPUStartTime)*1e3/TIMES);
        }
        double far[2][2] = {};
        for (size_t way = 0; way < 2; ++way) for (int what = 0; what < 2; ++what) {
            const auto & right = what ? out : state;
            const float * is = in(what ? sums[way] : after[way]);
            double a = 0, b = 0;
            for (size_t i = 0; i < right.size(); ++i) { const double d = double(is[i]) - right[i]; a += d*d; b += right[i]*right[i]; }
            far[way][what] = std::sqrt(a/b);
            if (!(far[way][what] < 1e-5)) bad = true;
        }
        printf("%3d rows, %2d kept: one after the other %6.3f ms, off by %.1e (state) %.1e (output) | eight at once %6.3f ms, off by %.1e %.1e\n", rows, kept, ms[0], far[0][0], far[0][1], ms[1], far[1][0], far[1][1]);
    }
    puts(bad ? "NOT good" : "good");
    return bad;
} }
