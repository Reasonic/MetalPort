// Performance map of an Apple GPU. Model-free, synthetic data, one self-contained file.
// clang++ -std=c++17 -fobjc-arc -O3 t_atlas_map.mm -framework Foundation -framework Metal -framework IOKit -o map
// map SECTION [quick|full] [filter]   sections: info matrix layer experts memory overhead arith scaling sustain
// Prints one JSON object per line. Times are GPU timestamps unless a name says "cpu".
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <functional>
#include <map>
#include <random>
#include <string>
#include <unistd.h>
#include <vector>
typedef std::string S;
typedef id<MTLComputeCommandEncoder> Enc;
typedef id<MTLBuffer> Buf;
typedef id<MTLComputePipelineState> Pipe;
static id<MTLDevice> dev;
static id<MTLCommandQueue> queue;
static bool full = false;
static S filter;
static int rounds = 7;
static double now() { return clock_gettime_nsec_np(CLOCK_UPTIME_RAW)*1e-9; }   // same clock as GPUStartTime

// ---------------------------------------------------------------- output
struct Row {
    S s = "{";
    Row & k(const char * n) { if (s.size() > 1) s += ", "; s += S("\"") + n + "\": "; return *this; }
    Row & t(const char * n, const S & v) { k(n); s += "\""; for (char c : v) { if (c == '"' || c == '\\') s += '\\'; if (c == '\n') s += "\\n"; else if ((unsigned char)c >= 32) s += c; } s += "\""; return *this; }
    Row & d(const char * n, double v) { k(n); char b[40]; if (!std::isfinite(v)) snprintf(b, 40, "null"); else snprintf(b, 40, "%.6g", v); s += b; return *this; }
    Row & l(const char * n, const std::vector<double> & v) { k(n); s += "["; for (size_t i = 0; i < v.size(); ++i) { char b[40]; snprintf(b, 40, "%s%.6g", i ? ", " : "", v[i]); s += b; } s += "]"; return *this; }
    void out() { printf("%s}\n", s.c_str()); fflush(stdout); }
};
struct Stat { double med = 0, lo = 0, hi = 0; std::vector<double> all; };
static Stat stat(std::vector<double> v) {
    Stat s; s.all = v; if (v.empty()) return s;
    std::sort(v.begin(), v.end());
    s.med = v.size() % 2 ? v[v.size()/2] : (v[v.size()/2] + v[v.size()/2 - 1])/2; s.lo = v.front(); s.hi = v.back();
    return s;
}
// A rate (work per second) with its spread; `work` in the unit wanted, times in seconds.
static Row & rate(Row & r, const char * unit, double work, const Stat & t) {
    std::vector<double> v; for (double x : t.all) v.push_back(work/x);
    const Stat s = stat(v);
    return r.d(unit, s.med).d("lo", s.lo).d("hi", s.hi).d("ms", t.med*1e3).d("n", v.size());
}
static Row & times(Row & r, const char * unit, double scale, const Stat & t) {
    return r.d(unit, t.med*scale).d("lo", t.lo*scale).d("hi", t.hi*scale).d("n", t.all.size());
}

// ---------------------------------------------------------------- Metal helpers
static S trouble;
static double gpu(const std::function<void(Enc)> & f, bool concurrent = true) {
    @autoreleasepool {
        id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences];
        Enc e = [cb computeCommandEncoderWithDispatchType:concurrent ? MTLDispatchTypeConcurrent : MTLDispatchTypeSerial];
        f(e);
        [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if (cb.error) trouble = cb.error.localizedDescription.UTF8String;
        return cb.GPUEndTime - cb.GPUStartTime;
    }
}
static const double WARM = 15e-3;
static Stat repeat(const std::function<void(Enc)> & f, int n = 0, int warm = 2, bool concurrent = true) {
    // The GPU lowers its clock after a few idle milliseconds, so first keep it busy with the same work for a while.
    std::vector<double> v; double busy = 0;
    for (int i = 0; i < warm || (busy < WARM && i < 500); ++i) busy += gpu(f, concurrent);
    for (int i = 0; i < (n ? n : rounds); ++i) v.push_back(gpu(f, concurrent));
    return stat(v);
}
struct Job { S name; std::vector<std::pair<S, S>> macros; const char * source; S function; Pipe p = nil; S error; double compile = 0; };
static void build(std::vector<Job> & jobs) {
    Job * js = jobs.data();
    dispatch_apply(jobs.size(), dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t i) { @autoreleasepool {
        Job & j = js[i];
        const double t = now();
        MTLCompileOptions * o = [MTLCompileOptions new];
        o.languageVersion = (MTLLanguageVersion)((4 << 16) + 0);
        // The headers come before the macros: names such as T and N are template parameters there.
        S text = "#include <metal_stdlib>\n#include <metal_tensor>\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\nusing namespace metal; using namespace mpp::tensor_ops;\n";
        for (auto & m : j.macros) text += "#define " + m.first + " " + m.second + "\n";
        text += j.source;
        NSError * error = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:@(text.c_str()) options:o error:&error];
        id<MTLFunction> f = lib ? [lib newFunctionWithName:@(j.function.c_str())] : nil;
        if (f) j.p = [dev newComputePipelineStateWithFunction:f error:&error];
        if (!j.p) { j.error = error ? error.localizedDescription.UTF8String : "function missing";
            
            size_t at = j.error.find("error:"); if (at != S::npos) j.error = j.error.substr(at);
            at = j.error.rfind("must be"); j.error = at != S::npos ? j.error.substr(at > 20 ? at - 20 : 0, 90) : j.error.substr(0, 260); }
        j.compile = now() - t;
    } });
}
static Pipe one(const char * source, const S & function, std::vector<std::pair<S, S>> macros = {}) {
    std::vector<Job> j(1); j[0] = {function, macros, source, function};
    build(j);
    if (!j[0].p) { Row().t("s", "error").t("name", function).t("error", j[0].error).out(); }
    return j[0].p;
}
static Buf buffer(size_t n, bool priv = false) {
    Buf b = [dev newBufferWithLength:std::max<size_t>(n, 16) options:(priv ? MTLResourceStorageModePrivate : MTLResourceStorageModeShared) | MTLResourceHazardTrackingModeUntracked];
    if (!b) { Row().t("s", "error").t("name", "buffer").d("bytes", n).out(); exit(1); }
    return b;
}
static S str(long v) { return std::to_string(v); }
static MTLSize sz(size_t a, size_t b = 1, size_t c = 1) { return MTLSizeMake(a, b, c); }

// ---------------------------------------------------------------- 1. matrix unit
// M output rows x N columns x K inner. SRC 0 registers, 1 threadgroup memory, 2 device (cached), 3 device (weights streamed),
// 4 inputs (left) in threadgroup memory and weights (right) in registers. SCOPE 0 one SIMD group, 1 all G SIMD groups together, 2 each thread alone.
static const char * MATRIX = R"METAL(
struct Args { int reps, zero; uint blocks; };
inline int lv(int m, int k) { return (m*7 + k*3)%5 - 2; }
inline int rv(int k, int n) { return (k*3 + n*5)%7 - 3; }
inline int rat(int e) { return TR ? rv(e%K, e/K) : rv(e/N, e%N); }
#if I4
#define RCOUNT (K*N/2)
inline RS rstore(int e) { return RS((rat(2*e) & 15) | (rat(2*e + 1) & 15) << 4); }
#else
#define RCOUNT (K*N)
inline RS rstore(int e) { return RS(rat(e)); }
#endif
kernel void fillr(device RS * p [[buffer(0)]], uint i [[thread_position_in_grid]]) { p[i] = rstore(i%RCOUNT); }
kernel void filll(device LT * p [[buffer(0)]], uint i [[thread_position_in_grid]]) { const int e = i%(M*K); p[i] = LT(lv(e/K, e%K)); }
#if TR
#define REXT dextents<int, 2>(K, N)
#else
#define REXT dextents<int, 2>(N, K)
#endif
kernel void probe(device LT * sl [[buffer(0)]], device RS * sr [[buffer(1)]], device DT * out [[buffer(2)]], device float * sums [[buffer(3)]],
        constant Args & a [[buffer(4)]], threadgroup float4 * tm [[threadgroup(0)]], uint tg [[threadgroup_position_in_grid]],
        ushort sg [[simdgroup_index_in_threadgroup]], ushort th [[thread_index_in_threadgroup]], ushort nth [[threads_per_threadgroup]]) {
    matmul2d<matmul2d_descriptor(M, N, K, false, TR, FAST, matmul2d_descriptor::mode::multiply_accumulate),
#if SCOPE == 0
        execution_simdgroup> mm;
#elif SCOPE == 1
        execution_simdgroups<G>> mm;
#else
        execution_thread> mm;
#endif
#if SRC == 0
    auto l = mm.get_left_input_cooperative_tensor<LT, RT, DT>();
    auto r = mm.get_right_input_cooperative_tensor<LT, RT, DT>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < l.get_capacity(); ++i) { auto at = l.get_multidimensional_index(i); l[i] = LT(lv(at[1], at[0] + a.zero)); }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < r.get_capacity(); ++i) { auto at = r.get_multidimensional_index(i); r[i] = RT(TR ? rv(at[0] + a.zero, at[1]) : rv(at[1] + a.zero, at[0])); }
#elif SRC == 1 || SRC == 4
    threadgroup LT * pl = (threadgroup LT *)tm; threadgroup RS * pr = (threadgroup RS *)((threadgroup char *)tm + LBYTES);
    for (int i = th; i < M*K; i += nth) pl[i] = LT(lv(i/K, i%K + a.zero));
    for (int i = th; i < RCOUNT; i += nth) pr[i] = rstore(i + a.zero);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    tensor<threadgroup LT, dextents<int, 2>, tensor_inline> l(pl, dextents<int, 2>(K, M));
#if SRC == 4
    auto r = mm.get_right_input_cooperative_tensor<LT, RT, DT>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < r.get_capacity(); ++i) { auto at = r.get_multidimensional_index(i); r[i] = RT(TR ? rv(at[0] + a.zero, at[1]) : rv(at[1] + a.zero, at[0])); }
#else
    tensor<threadgroup RT, dextents<int, 2>, tensor_inline> r((threadgroup RP *)pr, REXT);
#endif
#else
    tensor<device LT, dextents<int, 2>, tensor_inline> l(sl, dextents<int, 2>(K, M));
    tensor<device RT, dextents<int, 2>, tensor_inline> r((device RP *)sr, REXT);
#endif
#if SCOPE == 2   // one product per thread: the sums stand in threadgroup memory
    threadgroup DT * own = (threadgroup DT *)((threadgroup char *)tm + LBYTES + RBYTES) + th*M*N;
    for (ushort i = 0; i < M*N; ++i) own[i] = 0;
    tensor<threadgroup DT, dextents<int, 2>, tensor_inline> c(own, dextents<int, 2>(N, M));
#else
    auto c = mm.get_destination_cooperative_tensor<decltype(l), decltype(r), DT>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < c.get_capacity(); ++i) c[i] = 0;
#endif
#if SRC == 3
    const uint first = (tg*G + sg)*uint(a.reps);
    for (int i = 0; i < a.reps; ++i) {
        tensor<device RT, dextents<int, 2>, tensor_inline> w((device RP *)(sr + ulong((first + i)%a.blocks)*RCOUNT), REXT);
        mm.run(l, w, c);
    }
#else
    for (int i = 0; i < a.reps; ++i) mm.run(l, r, c);
#endif
    float s = 0;
#if SCOPE == 2
    for (ushort i = 0; i < M*N; ++i) { s += float(own[i]); if (tg == 0 && th == 0) out[i] = own[i]; }
#else
    for (ushort i = 0; i < c.get_capacity(); ++i) if (c.is_valid_element(i)) {
        auto at = c.get_multidimensional_index(i);
        s += float(c[i]);
        if (tg == 0 && (sg == 0 || SCOPE == 1) && (th == 0 || SCOPE != 2)) out[at[1]*N + at[0]] = c[i];
    }
#endif
    sums[tg*G + sg] = simd_sum(s);
}
)METAL";
struct Fmt { S name, l, r, rs, rp, d; double lb, rb; bool i4 = false; };
static const std::vector<Fmt> FMTS = {
    {"half*half", "half", "half", "half", "half", "float", 2, 2},
    {"int8*int8", "int8_t", "int8_t", "int8_t", "int8_t", "int", 1, 1},
    {"float*float", "float", "float", "float", "float", "float", 4, 4},
    {"bfloat*bfloat", "bfloat", "bfloat", "bfloat", "bfloat", "float", 2, 2},
    {"half*int8", "half", "int8_t", "int8_t", "int8_t", "float", 2, 1},
    {"float*half", "float", "half", "half", "half", "float", 4, 2},
    {"int8*int4", "int8_t", "int4b_format", "uchar", "uchar", "int", 1, .5, true},
    {"half*int4", "half", "int4b_format", "uchar", "uchar", "float", 2, .5, true},
    {"bfloat*int8", "bfloat", "int8_t", "int8_t", "int8_t", "float", 2, 1},
};
struct Mat { Fmt f; int M, N, K, src, tr, fast, scope = 0; };
static Job matjob(const Mat & m, const char * fn, int G) {
    Job j; j.source = MATRIX; j.function = fn;
    j.macros = {{"M", str(m.M)}, {"N", str(m.N)}, {"K", str(m.K)}, {"SRC", str(m.src)}, {"TR", str(m.tr)}, {"FAST", m.fast ? "true" : "false"}, {"SCOPE", str(m.scope)}, {"G", str(G)},
        {"LT", m.f.l}, {"RT", m.f.r}, {"RS", m.f.rs}, {"RP", m.f.rp}, {"DT", m.f.d}, {"I4", m.f.i4 ? "1" : "0"}, {"LBYTES", str(size_t(m.M*m.K*m.f.lb + 15) & ~15)}, {"RBYTES", str(size_t(m.N*m.K*m.f.rb + 15) & ~15)}};
    return j;
}
static const char * SRCS[] = {"registers", "threadgroup", "device cached", "device stream", "weights registers, inputs threadgroup"};
static const char * SCOPES[] = {"simdgroup", "4 simdgroups", "thread"};
struct MArgs { int reps, zero; uint32_t blocks; };
static void run_matrix(const std::vector<Mat> & mats) {
    const int G = 4;
    std::vector<Job> jobs;
    for (auto & m : mats) jobs.push_back(matjob(m, "probe", G));
    std::vector<int> fills;   // extra pipelines for the device sources
    for (auto & m : mats) { fills.push_back(-1); if (m.src == 2 || m.src == 3) { fills.back() = jobs.size(); jobs.push_back(matjob(m, "filll", G)); jobs.push_back(matjob(m, "fillr", G)); } }
    const double t0 = now();
    build(jobs);
    Row().t("s", "compile").d("pipelines", jobs.size()).d("seconds", now() - t0).out();
    const size_t big = size_t(1) << 28;
    static Buf left = buffer(1 << 20), right = buffer(big, true), out = buffer(128*256*4), sums = buffer(1 << 22);
    for (size_t i = 0; i < mats.size(); ++i) {
        const Mat & m = mats[i];
        Row r; r.t("s", "matrix").t("format", m.f.name).t("source", SRCS[m.src]).d("M", m.M).d("N", m.N).d("K", m.K).d("tr", m.tr).d("fast", m.fast).t("scope", SCOPES[m.scope]);
        Pipe p = jobs[i].p;
        const size_t lbytes = size_t(m.M*m.K*m.f.lb + 15) & ~15, rbytes = m.N*m.K*m.f.rb, tgm = m.src == 1 || m.src == 4 ? lbytes + ((rbytes + 15) & ~15) + (m.scope == 2 ? 32*G*m.M*m.N*4 : 0) : 16;
        if (!p) { r.t("error", jobs[i].error).out(); continue; }
        if (tgm > dev.maxThreadgroupMemoryLength) { r.t("error", "threadgroup memory").out(); continue; }
        if (p.maxTotalThreadsPerThreadgroup < 32u*G) { r.t("error", "threads " + str(p.maxTotalThreadsPerThreadgroup)).out(); continue; }
        const double unit = double(m.M)*m.N*m.K, per = m.scope == 0 ? G : m.scope == 1 ? 1 : 32*G;   // products per threadgroup and turn
        MArgs a = {int(std::clamp(16e6/unit, 16., 8192.)), 0, 1};
        size_t groups = 640;
        if (m.src == 2 || m.src == 3) {
            Pipe fl = jobs[fills[i]].p, fr = jobs[fills[i] + 1].p;
            if (!fl || !fr) { r.t("error", "fill").out(); continue; }
            const size_t block = m.f.i4 ? m.N*m.K/2 : m.N*m.K, esz = m.f.i4 ? 1 : size_t(m.f.rb);
            a.blocks = m.src == 3 ? big/(block*esz) : 1;
            if (m.src == 3) { a.reps = std::max<int>(1, 65536/(block*esz)); groups = big/(size_t(a.reps)*block*esz*G); }
            const size_t cells = a.blocks*block;
            gpu([&](Enc e) {
                [e setComputePipelineState:fl]; [e setBuffer:left offset:0 atIndex:0]; [e dispatchThreads:sz(m.M*m.K) threadsPerThreadgroup:sz(64)];
                [e setComputePipelineState:fr]; [e setBuffer:right offset:0 atIndex:0]; [e dispatchThreads:sz(cells) threadsPerThreadgroup:sz(256)]; });
        }
        auto go = [&](Enc e) {
            [e setComputePipelineState:p]; [e setBuffer:left offset:0 atIndex:0]; [e setBuffer:right offset:0 atIndex:1]; [e setBuffer:out offset:0 atIndex:2]; [e setBuffer:sums offset:0 atIndex:3];
            [e setBytes:&a length:sizeof a atIndex:4]; [e setThreadgroupMemoryLength:tgm atIndex:0];
            [e dispatchThreadgroups:sz(groups) threadsPerThreadgroup:sz(32*G)]; };
        trouble = "";
        if (m.src != 3) for (int k = 0; k < 3; ++k) { const double t = gpu(go); groups = std::clamp<size_t>(groups*2e-3/std::max(t, 1e-6), 160, 200000); }
        memset(out.contents, 0, m.M*m.N*4);
        const Stat t = repeat(go, 0, 1);
        long wrong = 0; double total = 0;
        for (int y = 0; y < m.M; ++y) for (int x = 0; x < m.N; ++x) {
            double e = 0; for (int k = 0; k < m.K; ++k) e += ((y*7 + k*3)%5 - 2)*((k*3 + x*5)%7 - 3);
            e *= a.reps; total += e;
            const double got = m.f.d == "int" ? ((int *)out.contents)[y*m.N + x] : ((float *)out.contents)[y*m.N + x];
            wrong += !(std::fabs(got - e) < .5);
        }
        if (m.scope != 1) for (size_t g = 0; g < groups*G; ++g) wrong += !(std::fabs(((float *)sums.contents)[g] - total*(m.scope == 2 ? 32 : 1)) <= 1e-5*unit*a.reps*3*(m.scope == 2 ? 32 : 1) + .5);
        rate(r, "tmacs", unit*a.reps*groups*per/1e12, t).d("reps", a.reps).d("groups", groups).d("wrong", wrong).d("compile", jobs[i].compile);
        if (m.src == 3) r.d("gbs", double(a.reps)*rbytes*groups*G/t.med/1e9);
        if (!trouble.empty()) r.t("error", trouble);
        r.out();
    }
}
static void matrix() {
    std::vector<Mat> v;
    auto want = [&](const S & s) { return filter.empty() || s.find(filter) != S::npos; };
    // What the header allows: registers for both operands need 16 or 32 on every side with one 32, a SIMD group scope needs multiples
    // of 8 (one side of 16), so 1 to 4 rows exist only as padding or in thread scope.
    if (!full) {   // quick: about 110 pipelines
        for (int f : {0, 1}) {
            for (int M : {16, 32}) v.push_back({FMTS[f], M, 32, 32, 0, 1, 0});
            for (int M : {8, 16, 32, 64}) for (int N : {32, 64, 128}) for (int K : {32, 64}) v.push_back({FMTS[f], M, N, K, 1, 1, 0});
            for (int M : {8, 16, 32, 64}) for (int N : {32, 64}) { v.push_back({FMTS[f], M, N, 32, 4, 1, 0}); v.push_back({FMTS[f], M, N, 64, 3, 1, 0}); }
        }
        for (int f = 2; f < (int)FMTS.size(); ++f) for (int M : {8, 16, 32}) v.push_back({FMTS[f], M, 64, 64, 1, 1, 0});
    } else for (int f = 0; f < (int)FMTS.size(); ++f) {
        if (!want(FMTS[f].name)) continue;
        const bool main = f < 3;
        if (!FMTS[f].i4) for (int M : {16, 32}) for (int N : {16, 32}) for (int K : {16, 32}) for (int fast : {0, 1}) if (M == 32 || N == 32 || K == 32) v.push_back({FMTS[f], M, N, K, 0, 1, fast});
        for (int M : {8, 16, 32, 64, 128}) for (int N : {8, 16, 32, 64, 128}) for (int K : {16, 32, 64, 128, 256}) if ((M > 8 || N > 8) && M*K*FMTS[f].lb + N*K*FMTS[f].rb <= 32768 - 32) v.push_back({FMTS[f], M, N, K, 1, 1, 0});
        if (!FMTS[f].i4) for (int M : {8, 16, 32, 64}) for (int N : {16, 32, 64}) for (int K : {16, 32, 64}) v.push_back({FMTS[f], M, N, K, 4, 1, 0});
        for (int M : {16, 32, 64, 128}) for (int N : {32, 64, 128}) for (int K : {32, 64}) if (M*K*FMTS[f].lb + N*K*FMTS[f].rb <= 32768 - 32) v.push_back({FMTS[f], M, N, K, 1, 1, 0, 1});
        if (main) for (int M : {8, 16, 32, 64}) for (int N : {32, 64}) { v.push_back({FMTS[f], M, N, 64, 1, 0, 0}); v.push_back({FMTS[f], M, N, 64, 1, 1, 1}); }
        for (int src : {2, 3}) for (int M : {8, 16, 32, 64}) for (int N : {32, 64, 128}) for (int K : {32, 64, 128}) v.push_back({FMTS[f], M, N, K, src, 1, 0});
        for (int M : {8, 16, 32}) for (int N : {32, 64, 128}) v.push_back({FMTS[f], M, N, 2048, 3, 1, 0});
    }
    if (filter == "thread") v.clear();
    // One product per thread is refused with a result in registers or threadgroup memory (macOS 27.3): kept as a test for other systems only.
    if (full && filter == "thread") for (int f : {0, 1, 2}) for (int M : {1, 2, 4, 8}) for (int N : {1, 4, 8, 16, 32}) for (int K : {16, 32, 64}) if (M*N <= 32) v.push_back({FMTS[f], M, N, K, 1, 1, 0, 2});
    run_matrix(v);
}

// ---------------------------------------------------------------- 2. a whole weight layer
static const char * LAYER = R"METAL(
struct Args { int K_, M_, rows, tiles, copies, loop, parts, none; ulong pitch, stride, out; };
#if Q == 5
struct B { half d, dmin; uchar scales[12]; uchar qh[32]; uchar qs[128]; };
#define PER 8
#elif Q == 3
struct B { half d, dmin; uchar scales[12]; uchar qs[128]; };
#define PER 8
#elif Q == 6
struct B { uchar ql[128]; uchar qh[64]; char scales[16]; half d; };
#define PER 8
#elif Q == 4
struct B { half d; ushort high; uchar scales[4]; uchar qs[128]; };
constant float LUT[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
#define PER 8
#else
struct B { half d; packed_char4 q[8]; };
#define PER 1
#endif
// Four consecutive weights of one output row: inputs 32*g + j .. + 3.
inline float4 four(device const B * p, int g, ushort j) {
    device const B & x = p[g/PER]; g %= PER;
#if Q == 5 || Q == 3
    device const uint * u = (device const uint *)x.scales;
    const ushort s = 8*(g & 3), n = 4*(g & 1);
    const uint a = u[0] >> s, b = u[1] >> s, c = u[2] >> s;
    const uint gain = g < 4 ? a & 63 : (c & 15) | ((a >> 2) & 48), bias = g < 4 ? b & 63 : ((c >> 4) & 15) | ((b >> 2) & 48);
    const uint lo = *(device const uint *)(x.qs + 32*(g/2) + j);
#if Q == 3
    const uint hi = 0;
#else
    const uint hi = *(device const uint *)(x.qh + j);
#endif
    return (float(x.d)*float(gain))*float4(as_type<uchar4>(((lo >> n) & 0x0f0f0f0fu) | (((hi >> g) & 0x01010101u) << 4))) - float(x.dmin)*float(bias);
#elif Q == 6
    const ushort seg = g & 3, top = g >> 2;
    const uint lo = as_type<uint>(uchar4(*(device const packed_uchar4 *)(x.ql + 64*top + 32*(seg & 1) + j))), hi = as_type<uint>(uchar4(*(device const packed_uchar4 *)(x.qh + 32*top + j)));
    return (float(x.d)*float(x.scales[2*g + j/16]))*(float4(as_type<uchar4>(((lo >> (4*(seg >> 1))) & 0x0f0f0f0fu) | (((hi >> (2*seg)) & 0x03030303u) << 4))) - 32.f);
#elif Q == 4
    const int ls = ((x.scales[g/2] >> (4*(g & 1))) & 15) | (((x.high >> (2*g)) & 3) << 4);
    const uint v = *(device const ushort *)(x.qs + 16*g + j/2);
    return (float(x.d)*float(ls - 32))*float4(LUT[v & 15], LUT[(v >> 4) & 15], LUT[(v >> 8) & 15], LUT[v >> 12]);
#else
    return float(x.d)*float4(char4(x.q[j/4]));
#endif
}
#if EXPERT   // tg.y is a use of an expert: its matrix number and its input rows stand in two lists
#define BASE(y) (w + ulong(ids[y])*a.stride)
#define XROW(y, t) list[int(y)*T + int(t)]
#define XROWS(y, t) list[int(y)*a.rows + int(t)]
#else
#define BASE(y) (w + ulong(y)*a.stride)
#define XROW(y, t) int(t)
#define XROWS(y, t) int(t)
#endif
#define SIG device const int * ids [[buffer(6)]], device const int * list [[buffer(7)]], device const char * w [[buffer(0)]], device const XT * x [[buffer(1)]], device float * dst [[buffer(2)]], constant Args & a [[buffer(3)]], \
    device const float * ws [[buffer(4)]], device const float * xs [[buffer(5)]], threadgroup char * tm [[threadgroup(0)]], uint2 tg [[threadgroup_position_in_grid]], \
    ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]], ushort th [[thread_index_in_threadgroup]]
#if KIND == 0   // read only: 64 KB per threadgroup of 128 threads
kernel void layer(SIG) {
    device const ulong4 * p = (device const ulong4 *)(w + ulong(tg.x)*65536) + th; ulong4 v = 0;
    const int left = int((a.stride*ulong(a.copies) - ulong(tg.x)*65536)/32) - th;   // the last group may be short
    for (int i = 0; i < 2048 && i < left; i += 128) v ^= p[i];
    if (all(v == ulong4(1, 2, 3, 4))) dst[0] = 1;
}
#elif KIND == 1 // ordinary SIMD groups. T == 0: decode only, the row sum is the result
kernel void layer(SIG) {
    const int r0 = tg.x*N;
    device const char * base = BASE(tg.y);
    device const B * rows[N];
    #pragma clang loop unroll(full)
    for (ushort r = 0; r < N; ++r) rows[r] = (device const B *)(base + ulong(min(r0 + r, a.M_ - 1))*a.pitch);
    const ushort j = 4*(lane%8);
#if T == 0
    vec<E, 4> acc[N]; for (ushort r = 0; r < N; ++r) acc[r] = 0;
    for (int g = 4*sg + lane/8; g < a.K_/32; g += 4*G) {
        #pragma clang loop unroll(full)
        for (ushort r = 0; r < N; ++r) acc[r] += vec<E, 4>(four(rows[r], g, j)*SCALE);
    }
    threadgroup float * part = (threadgroup float *)tm;
    for (ushort r = 0; r < N; ++r) part[sg*N + r] = simd_sum(dot(float4(acc[r]), float4(1)));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (th < N && r0 + th < a.M_) { float s = 0; for (ushort i = 0; i < G; ++i) s += part[i*N + th]; dst[ulong(tg.y)*a.out + r0 + th] = s/SCALE; }
#else
    int xr[T]; for (ushort t = 0; t < T; ++t) xr[t] = XROW(tg.y, t);
    float acc[N][T];
    #pragma clang loop unroll(full)
    for (ushort r = 0; r < N; ++r) for (ushort t = 0; t < T; ++t) acc[r][t] = 0;
    for (int g = 4*sg + lane/8; g < a.K_/32; g += 4*G) {
        float4 v[T];
        #pragma clang loop unroll(full)
        for (ushort t = 0; t < T; ++t) v[t] = float4(*(device const vec<XT, 4> *)(x + xr[t]*a.K_ + 32*g + j));
        #pragma clang loop unroll(full)
        for (ushort r = 0; r < N; ++r) {
            const float4 q = four(rows[r], g, j);
            #pragma clang loop unroll(full)
            for (ushort t = 0; t < T; ++t) acc[r][t] += dot(q, v[t]);
        }
    }
    threadgroup float * part = (threadgroup float *)tm;
    #pragma clang loop unroll(full)
    for (ushort r = 0; r < N; ++r) for (ushort t = 0; t < T; ++t) { const float s = simd_sum(acc[r][t]); if (lane == 0) part[(sg*T + t)*N + r] = s; }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort i = th; i < N*T; i += 32*G) { float s = 0; for (ushort k = 0; k < G; ++k) s += part[k*T*N + i];
        if (r0 + i%N < a.M_) dst[ulong(tg.y)*a.out + ulong(i/N)*a.M_ + r0 + i%N] = s; }
#endif
}
#elif KIND == 2 // matrix unit, one SIMD group per tile, groups of KB inputs dealt out to G SIMD groups, sums added at the end
#if FLIP
#define DESC matmul2d_descriptor(N, T, KB, false, true, RELAXED, matmul2d_descriptor::mode::multiply_accumulate)
#else
#define DESC matmul2d_descriptor(T, N, KB, false, true, RELAXED, matmul2d_descriptor::mode::multiply_accumulate)
#endif
kernel void layer(SIG) {
    threadgroup DT * part = (threadgroup DT *)tm;
    const int most = a.loop ? a.tiles*a.copies : 1;
    for (int turn = a.loop ? int(tg.x) : 0; turn < most; turn += max(a.loop, 1)) {
    const uint2 at_ = a.loop ? uint2(turn%a.tiles, turn/a.tiles) : uint2(tg.x%a.tiles, tg.y);
    const int split = a.loop ? 0 : tg.x/a.tiles;   // which share of the inputs, when they are split over threadgroups
    const int r0 = at_.x*N;
    matmul2d<DESC, execution_simdgroup> mm;
    device const char * base = BASE(at_.y);
#if STORED
    typedef tensor<device E, dextents<int, 2>, tensor_inline> D;
    D wt((device E *)base, dextents<int, 2>(a.K_, a.M_)), xt((device E *)x, dextents<int, 2>(a.K_, a.rows));
    auto c = mm.get_destination_cooperative_tensor<D, D, DT>();
#else
#if FLIP
    auto wt = mm.get_left_input_cooperative_tensor<E, XT, float>();
    auto xt = mm.get_right_input_cooperative_tensor<E, XT, float>();
    auto c = mm.get_destination_cooperative_tensor<decltype(wt), decltype(xt), float>();
#else
#if XDEV
    typedef tensor<device XT, dextents<int, 2>, tensor_inline> DX;
    DX xt((device XT *)x, dextents<int, 2>(a.K_, T));
#else
    auto xt = mm.get_left_input_cooperative_tensor<XT, E, float>();
#endif
    auto wt = mm.get_right_input_cooperative_tensor<XT, E, float>();
    auto c = mm.get_destination_cooperative_tensor<decltype(xt), decltype(wt), float>();
#endif
    // Where each run of four slots belongs is asked once, before the loop.
    device const B * wr[32]; ushort wj[32]; device const XT * xp[32]; bool xl[32];
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < wt.get_capacity()/RUNW; ++i) { auto at = wt.get_multidimensional_index(ushort(RUNW*i)); const bool ok = wt.is_valid_element(ushort(RUNW*i));
        wj[i] = ok ? at[0] : 0; wr[i] = (device const B *)(base + ulong(min(r0 + (ok ? int(at[1]) : 0), a.M_ - 1))*a.pitch); }
#if !XDEV
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < xt.get_capacity()/RUNX; ++i) { auto at = xt.get_multidimensional_index(ushort(RUNX*i)); const bool ok = xt.is_valid_element(ushort(RUNX*i)) && int(at[1]) < a.rows;
        xl[i] = ok; xp[i] = x + (ok ? XROWS(at_.y, at[1])*a.K_ + int(at[0]) : 0); }
#endif
#endif
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < c.get_capacity(); ++i) c[i] = 0;
    for (int g = split*G + sg; g < a.K_/KB; g += G*a.parts) {
#if STORED
        D wb((device E *)base + ulong(min(r0, a.M_ - N))*a.K_ + g*KB, dextents<int, 2>(a.K_, N)), xb((device E *)x + g*KB, dextents<int, 2>(a.K_, T));
        mm.run(xb, wb, c);
#else
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < wt.get_capacity()/RUNW; ++i) {
#if RUNW == 4
            const vec<E, 4> v = vec<E, 4>(four(wr[i], g, wj[i]));
            wt[4*i] = v[0]; wt[4*i + 1] = v[1]; wt[4*i + 2] = v[2]; wt[4*i + 3] = v[3];
#else
            const vec<E, 4> v = vec<E, 4>(four(wr[i], g, wj[i] & ~3));
            #pragma clang loop unroll(full)
            for (ushort k = 0; k < RUNW; ++k) wt[RUNW*i + k] = v[(wj[i] & 3) + k];
#endif
        }
#if XDEV
        DX xb((device XT *)x + 32*g, dextents<int, 2>(a.K_, T));
        mm.run(xb, wt, c);
#else
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < xt.get_capacity()/RUNX; ++i) {
#if RUNX == 1
            xt[i] = xl[i] ? xp[i][32*g] : XT(0);
#else
            const vec<XT, RUNX> v = xl[i] ? *(device const vec<XT, RUNX> *)(xp[i] + 32*g) : vec<XT, RUNX>(0);
            #pragma clang loop unroll(full)
            for (ushort k = 0; k < RUNX; ++k) xt[RUNX*i + k] = v[k];
#endif
        }
#if FLIP
        mm.run(wt, xt, c);
#else
        mm.run(xt, wt, c);
#endif
#endif
#endif
    }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < c.get_capacity(); ++i) if (c.is_valid_element(i)) { auto at = c.get_multidimensional_index(i);
#if FLIP
        part[(sg*T + at[0])*N + at[1]] = c[i];
#else
        part[(sg*T + at[1])*N + at[0]] = c[i];
#endif
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
#if STORED
    const int first = min(r0, a.M_ - N);
#else
    const int first = r0;
#endif
    for (int i = th; i < N*a.rows; i += 32*G) { DT s = 0; for (ushort k = 0; k < G; ++k) s += part[k*T*N + i];
        const int row = first + i%N;
        if (row < a.M_) dst[ulong(at_.y*a.parts + split)*a.out + ulong(i/N)*a.M_ + row] = GAIN; }
    if (a.loop) threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
#elif KIND == 3 // decode N outputs x KB inputs into threadgroup memory together, then each SIMD group multiplies N/G outputs
kernel void layer(SIG) {
    constexpr int part = N/G;
    matmul2d<matmul2d_descriptor(T, part, KB, false, true, false, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroup> mm;
    typedef tensor<device XT, dextents<int, 2>, tensor_inline> D;
    typedef tensor<threadgroup E, dextents<int, 2>, tensor_inline> L;
    auto c = mm.get_destination_cooperative_tensor<D, L, float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < c.get_capacity(); ++i) c[i] = 0;
    threadgroup E * buf = (threadgroup E *)tm;
    device const char * base = w + ulong(tg.y)*a.stride;
    const int r0 = tg.x*N;
    for (int k = 0; k < a.K_; k += KB) {
        for (int i = th; i < N*KB/4; i += 32*G) {
            const int row = i/(KB/4), at = 4*(i%(KB/4));
            *(threadgroup vec<E, 4> *)(buf + 4*i) = vec<E, 4>(four((device const B *)(base + ulong(min(r0 + row, a.M_ - 1))*a.pitch), (k + at)/32, at%32));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        D xb((device XT *)x + k, dextents<int, 2>(a.K_, T));
        L wb(buf + sg*part*KB, dextents<int, 2>(KB, part));
        mm.run(xb, wb, c);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    for (ushort i = 0; i < c.get_capacity(); ++i) if (c.is_valid_element(i)) { auto at = c.get_multidimensional_index(i);
        const int row = r0 + sg*part + at[0];
        if (row < a.M_ && at[1] < a.rows) dst[ulong(tg.y)*a.out + ulong(at[1])*a.M_ + row] = c[i]; }
}
#endif
)METAL";
static const char * MERGE = R"METAL(
kernel void merge(device const float * s [[buffer(0)]], device float * d [[buffer(1)]], constant ulong & out [[buffer(2)]], constant int & parts [[buffer(3)]], uint2 i [[thread_position_in_grid]]) {
    float v = 0; for (int p = 0; p < parts; ++p) v += s[ulong(i.y*parts + p)*out + i.x]; d[ulong(i.y)*out + i.x] = v; }
kernel void glu(device const float * s [[buffer(0)]], device half * d [[buffer(1)]], constant uint & n [[buffer(2)]], uint i [[thread_position_in_grid]]) { const float g = s[i]; d[i] = half(g/(1 + exp(-g))*s[i + n]); }
)METAL";
struct LArgs { int K, M, rows, tiles, copies, loop, parts, none; uint64_t pitch, stride, out; };
static float h2f(const uint8_t * p) { __fp16 v; memcpy(&v, p, 2); return v; }
static void cpu_row(int q, const uint8_t * p, int K, float * o) {   // block layouts as documented by ggml
    static const float lut[16] = {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113};
    for (int k = 0; k < K; ++k) {
        const int i = k%256, g = i/32, j = k%32;
        if (q == 8) { const uint8_t * b = p + k/32*34; o[k] = h2f(b)*(int8_t)b[2 + j]; }
        if (q == 6) { const uint8_t * b = p + k/256*210; const int h = i/128, s = i%128/32;
            const int lo = (b[64*h + 32*(s & 1) + j] >> (4*(s >> 1))) & 15, hi = (b[128 + 32*h + j] >> (2*s)) & 3;
            o[k] = h2f(b + 208)*(int8_t)b[192 + i/16]*((lo | hi << 4) - 32); }
        if (q == 5 || q == 3) { const uint8_t * b = p + k/256*(q == 5 ? 176 : 144), * s = b + 4;
            const int sc = g < 4 ? s[g] & 63 : (s[8 + g - 4] & 15) | ((s[g - 4] >> 6) << 4), mn = g < 4 ? s[4 + g] & 63 : (s[8 + g - 4] >> 4) | ((s[g] >> 6) << 4);
            const int code = ((b[(q == 5 ? 48 : 16) + 32*(g/2) + j] >> (4*(g & 1))) & 15) | (q == 5 ? ((b[16 + j] >> g) & 1) << 4 : 0);
            o[k] = h2f(b)*sc*code - h2f(b + 2)*mn; }
        if (q == 4) { const uint8_t * b = p + k/256*136; uint16_t high; memcpy(&high, b + 2, 2);
            const int ls = ((b[4 + g/2] >> (4*(g & 1))) & 15) | (((high >> (2*g)) & 3) << 4);
            o[k] = h2f(b)*(ls - 32)*lut[(b[8 + 16*g + j/2] >> (4*(j & 1))) & 15]; }
    }
}
struct Way { S name; int kind, T, N, KB, G, flip; S e, x; int parts = 1; bool relaxed = false; };   // T 0 = decode only
static S qname(int q) { return q == 3 ? "Q4_K" : q == 5 ? "Q5_K" : q == 6 ? "Q6_K" : q == 8 ? "Q8_0" : q == 4 ? "IQ4_XS" : q == 1 ? "stored INT8" : "stored FP16"; }
// Which element does each slot of a matrix operand in registers hold? Four neighbours along the inner dimension in a row for FP16; other types are looked up.
static const char * LAYOUT = R"METAL(
kernel void slots(device ushort2 * out [[buffer(0)]], ushort lane [[thread_index_in_simdgroup]]) {
    matmul2d<matmul2d_descriptor(16, 32, 32, false, true, RELAXED, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroup> mm;
    auto l = mm.get_left_input_cooperative_tensor<LT, RT, DT>(); auto r = mm.get_right_input_cooperative_tensor<LT, RT, DT>();
    for (ushort i = 0; i < 64; ++i) { ushort2 a = 65535, b = 65535;
        if (i < l.get_capacity() && l.is_valid_element(i)) { auto at = l.get_multidimensional_index(i); a = ushort2(at[0], at[1]); }
        if (i < r.get_capacity() && r.is_valid_element(i)) { auto at = r.get_multidimensional_index(i); b = ushort2(at[0], at[1]); }
        out[lane*64 + i] = a; out[2048 + lane*64 + i] = b; }
}
)METAL";
static std::vector<int> layout(const S & l, const S & r, const S & d, bool print, bool relaxed = false) {
    Pipe p = one(LAYOUT, "slots", {{"LT", l}, {"RT", r}, {"DT", d}, {"RELAXED", relaxed ? "true" : "false"}}); if (!p) return {4, 4};
    std::vector<int> runs;
    Buf o = buffer(4096*4); gpu([&](Enc e) { [e setComputePipelineState:p]; [e setBuffer:o offset:0 atIndex:0]; [e dispatchThreads:sz(32) threadsPerThreadgroup:sz(32)]; });
    const uint16_t (*at)[2] = (const uint16_t (*)[2])o.contents;
    for (int side : {0, 1}) {
        int run = 4, used = 0;
        for (int lane = 0; lane < 32; ++lane) for (int i = 0; i < 64; ++i) { const auto a = at[side*2048 + lane*64 + i]; if (a[0] == 65535) continue; ++used;
            for (int n : {4, 2}) if (run >= n && i%n) { const auto f = at[side*2048 + lane*64 + i - i%n]; if (a[0] != f[0] + i%n || a[1] != f[1] || f[0]%n) run = n/2; } }
        runs.push_back(run);
        if (print) { Row w; w.t("s", "info").t("layout", l + "*" + r + (relaxed ? " relaxed" : "")).t("operand", side ? "weights 32x32" : "inputs 16x32").d("run", run).d("slots", used);
            for (int lane : {0, 1, 8}) { S text; for (int i = 0; i < 12; ++i) { const auto a = at[side*2048 + lane*64 + i]; text += a[0] == 65535 ? "- " : str(a[0]) + "," + str(a[1]) + " "; } w.t(("lane" + str(lane)).c_str(), text); } w.out(); }
    }
    return runs;   // inputs, weights
}
static std::vector<int> run_of(const S & x, const S & e, bool relaxed) {
    static std::map<S, std::vector<int>> known;
    if (x != "float" && e != "float") return {4, 4};
    const S name = x + e + (relaxed ? "relaxed" : "");
    if (!known.count(name)) known[name] = layout(x, e, "float", false, relaxed);
    return known[name];
}
static Job layerjob(int q, const Way & w, bool expert = false) {
    Job j; j.source = LAYER; j.function = "layer";
    const bool stored = q < 3;
    j.macros = {{"Q", str(q)}, {"KIND", str(w.kind)}, {"T", str(w.T)}, {"N", str(w.N)}, {"KB", str(w.KB)}, {"G", str(w.G)}, {"FLIP", str(w.flip == 1)}, {"XDEV", str(w.flip == 2)}, {"E", w.e}, {"XT", w.x},
        {"STORED", stored ? "1" : "0"}, {"EXPERT", expert ? "1" : "0"}, {"RELAXED", w.relaxed ? "true" : "false"}, {"RUNW", str(run_of(w.x, w.e, w.relaxed)[w.flip != 1])}, {"RUNX", str(run_of(w.x, w.e, w.relaxed)[w.flip == 1])}, {"DT", q == 1 ? "int" : "float"}, {"GAIN", q == 1 ? "float(s)*ws[row]*xs[i/N]" : "s"}, {"SCALE", w.e == "half" ? "64.f" : "1.f"}};
    return j;
}
static void layer() {
    struct Shape { int K, M; };
    const std::vector<Shape> shapes = {{2048, 12288}, {2048, 2048}, {4096, 2048}, {8192, 260}, {2048, 512}, {512, 2048}};   // the last two: one expert
    const std::vector<int> ROWS = {1, 2, 4, 8, 16, 32};
    Pipe merge = one(MERGE, "merge");
    for (int q : {5, 6, 8, 4, 1, 2}) {
        const S only = filter.find(':') == S::npos ? "" : filter.substr(filter.find(':') + 1);   // FORMAT:WAY picks some kernels
        if (!filter.empty() && qname(q).find(filter.substr(0, filter.find(':'))) == S::npos) continue;
        if (!full && q == 2) continue;
        std::vector<Way> ways;
        const S st = q == 1 ? "int8_t" : "half";
        if (q >= 4) {
            ways.push_back({"read", 0, 0, 1, 32, 4, 0, "float", "float"});
            ways.push_back({"decode FP32", 1, 0, 8, 32, 4, 0, "float", "float"});
            if (full) ways.push_back({"decode FP16", 1, 0, 8, 32, 4, 0, "half", "float"});
            for (int T : ROWS) ways.push_back({"simd", 1, T, T == 32 ? 2 : 4, 32, T == 32 ? 8 : 4, 0, "float", "float"});
            // Both operands in registers: 16 or 32 rows, 32 outputs, 32 inputs. Fewer rows are padded.
            for (int T : {16, 32}) ways.push_back({"tile", 2, T, 32, 32, 8, 0, "half", "half"});
            for (int T : {8, 16, 32}) ways.push_back({"tile, inputs from device", 2, T, 32, 32, 8, 2, "half", "half"});
            ways.push_back({"tgmem", 3, 16, 128, 64, 4, 0, "half", "half"});
            for (int c : {4, 8}) ways.push_back({"tile, inputs split over threadgroups", 2, 16, 32, 32, c == 4 ? 8 : 4, 0, "half", "half", c});
            if (full) {
                for (int T : {16, 32}) ways.push_back({"tile", 2, T, 32, 32, 4, 0, "half", "half"});
                ways.push_back({"flip", 2, 16, 32, 32, 8, 1, "half", "half"}); ways.push_back({"tile FP32", 2, 16, 32, 32, 8, 0, "float", "float"}); ways.push_back({"tile, inputs FP32, weights FP16", 2, 16, 32, 32, 8, 0, "half", "float"});
                // The unit's switch for relaxed precision: 4 times the FP32 rate. rms and worst show what the results lose.
                ways.push_back({"tile FP32, relaxed", 2, 16, 32, 32, 8, 0, "float", "float", 1, true}); ways.push_back({"tile, inputs FP32, weights FP16, relaxed", 2, 16, 32, 32, 8, 0, "half", "float", 1, true}); ways.push_back({"tile, relaxed", 2, 16, 32, 32, 8, 0, "half", "half", 1, true});
                for (int T : {8, 16}) ways.push_back({"tile, inputs from device", 2, T, 64, 32, 8, 2, "half", "half"});
                for (int T : {8, 32}) ways.push_back({"tgmem", 3, T, 128, 64, 4, 0, "half", "half"});
                for (int T : {8, 16, 32}) { ways.push_back({"tgmem", 3, T, 64, 128, 2, 0, "half", "half"}); ways.push_back({"tgmem", 3, T, 256, 32, 8, 0, "half", "half"}); }
            }
        } else for (int T : {8, 16, 32}) if (full || T == 16) {
            ways.push_back({"tile", 2, T, 64, 64, 4, 0, st, st});
            if (full) { ways.push_back({"tile", 2, T, 32, 64, 8, 0, st, st}); if (T < 32) ways.push_back({"tile", 2, T, 128, 64, 4, 0, st, st}); ways.push_back({"tile", 2, T, 64, 128, 4, 0, st, st}); ways.push_back({"tile", 2, T, 64, 64, 8, 0, st, st}); }
        }
        if (!only.empty()) ways.erase(std::remove_if(ways.begin(), ways.end(), [&](const Way & w) { return w.name.find(only) == S::npos; }), ways.end());
        std::vector<Job> jobs; for (auto & w : ways) jobs.push_back(layerjob(q, w));
        const double t0 = now(); build(jobs);
        Row().t("s", "compile").t("name", qname(q)).d("pipelines", jobs.size()).d("seconds", now() - t0).out();
        for (size_t i = 0; i < ways.size(); ++i) if (!jobs[i].p) Row().t("s", "layer").t("format", qname(q)).t("way", ways[i].name).d("T", ways[i].T).d("N", ways[i].N).t("error", jobs[i].error).out();
        for (auto & s : shapes) { @autoreleasepool {
            if (!full && s.K == 2048 && s.M == 2048) continue;
            if (s.M*s.K == 1 << 20 && (!full || q != 4)) continue;
            const size_t block = q == 8 ? 34 : q == 6 ? 210 : q == 5 ? 176 : 136, each = q == 8 ? 32 : 256;
            const size_t pitch = q == 1 ? s.K : q == 2 ? 2*s.K : s.K/each*block, size = pitch*s.M, stride = (size + 16383) & ~size_t(16383);
            const int copies = std::clamp<int>((size_t(full ? 384 : 256) << 20)/stride, 1, 96), top = 32;
            const size_t outs = size_t(s.M)*top;
            Buf w = buffer(stride*copies), x = buffer(size_t(s.K)*top*4), xh = buffer(size_t(s.K)*top*2), x8 = buffer(size_t(s.K)*top), ws = buffer(s.M*4), xs = buffer(top*4), d = buffer(outs*4*copies);
            std::mt19937 rng(11); std::normal_distribution<float> normal;
            uint8_t * b = (uint8_t *)w.contents;
            std::vector<float> dense(size_t(s.M)*s.K);
            float * dn = dense.data(), * wsp = (float *)ws.contents;
            if (q >= 4) {
                for (size_t i = 0; i + 4 <= size; i += 4) { const uint32_t v = rng(); memcpy(b + i, &v, 4); }
                for (size_t i = 0; i < size; i += block) {
                    const __fp16 v = (q == 4 ? 1e-4 : 2e-5)*(1 + (rng()%100)/50.), m = 3.1e-4*(1 + (rng()%100)/200.);
                    memcpy(b + i + (q == 6 ? 208 : 0), &v, 2); if (q == 5) memcpy(b + i + 2, &m, 2);
                }
                dispatch_apply(s.M, dispatch_get_global_queue(0, 0), ^(size_t r) { cpu_row(q, b + r*pitch, s.K, dn + r*s.K); });
            } else for (int r = 0; r < s.M; ++r) { wsp[r] = 1e-3f*(1 + r%7);
                for (int k = 0; k < s.K; ++k) { const int v = int(rng()%255) - 127; if (q == 1) { ((int8_t *)b)[size_t(r)*s.K + k] = v; dn[size_t(r)*s.K + k] = wsp[r]*v; } else { ((__fp16 *)b)[size_t(r)*s.K + k] = v/64.f; dn[size_t(r)*s.K + k] = v/64.f; } } }
            for (int c = 1; c < copies; ++c) memcpy(b + stride*c, b, size);
            float * xf = (float *)x.contents;
            for (int t = 0; t < top; ++t) {
                float m = 0; for (int k = 0; k < s.K; ++k) { const float v = normal(rng); xf[size_t(t)*s.K + k] = v; m = std::max(m, std::fabs(v)); }
                ((float *)xs.contents)[t] = m/127;
                for (int k = 0; k < s.K; ++k) { const float v = xf[size_t(t)*s.K + k]; ((__fp16 *)xh.contents)[size_t(t)*s.K + k] = v; ((int8_t *)x8.contents)[size_t(t)*s.K + k] = std::lrint(v/(m/127)); }
            }
            Buf parts = nil;
            std::vector<float> ref(outs), span(s.M), sums(s.M);
            float * rp = ref.data(), * sp = span.data(), * su = sums.data(); const float * xsp = (const float *)xs.contents; const int8_t * xi = (const int8_t *)x8.contents;
            dispatch_apply(s.M, dispatch_get_global_queue(0, 0), ^(size_t r) {
                const float * v = dn + r*s.K; double n = 0, a = 0;
                for (int k = 0; k < s.K; ++k) { n += double(v[k])*v[k]; a += v[k]; }
                sp[r] = std::sqrt(n); su[r] = a;
                for (int t = 0; t < top; ++t) { double y = 0; if (q == 1) for (int k = 0; k < s.K; ++k) y += double(v[k])*(xsp[t]*xi[size_t(t)*s.K + k]); else for (int k = 0; k < s.K; ++k) y += double(v[k])*xf[size_t(t)*s.K + k]; rp[size_t(t)*s.M + r] = y; }
            });
            for (size_t i = 0; i < ways.size(); ++i) {
                const Way & v = ways[i]; Pipe p = jobs[i].p;
                if (!p) continue;
                std::vector<int> rows;
                if (v.T == 0) rows = {0};
                else if (v.name == "simd") rows = {v.T};
                else for (int r : ROWS) if (r <= v.T && (v.T < 32 || r > 16)) rows.push_back(r);
                const size_t tgm = v.kind == 3 ? v.N*v.KB*2 : v.kind == 2 ? size_t(v.G)*v.T*v.N*4 : v.kind == 1 ? size_t(v.G)*std::max(v.T, 1)*v.N*4 : 16;
                for (int r : rows) {
                    Row o; o.t("s", "layer").t("format", qname(q)).d("K", s.K).d("M", s.M).t("way", v.name).d("rows", r).d("T", v.T).d("N", v.N).d("KB", v.KB).d("G", v.G).d("parts", v.parts).t("type", v.e);
                    if (tgm > dev.maxThreadgroupMemoryLength) { o.t("error", "threadgroup memory").out(); continue; }
                    if (p.maxTotalThreadsPerThreadgroup < 32u*v.G) { o.t("error", "threads " + str(p.maxTotalThreadsPerThreadgroup)).out(); continue; }
                    if (v.parts > 1 && s.M > 4096) continue;   // enough tiles already
                    if (v.parts > 1 && !parts.length) parts = buffer(outs*4*copies*8);
                    LArgs a = {s.K, s.M, r, (s.M + v.N - 1)/v.N, copies, 0, v.parts, 0, pitch, stride, outs};
                    auto join = [&](Enc e, int first, int many) { if (v.parts < 2) return;
                        [e memoryBarrierWithScope:MTLBarrierScopeBuffers]; [e setComputePipelineState:merge]; [e setBuffer:parts offset:outs*4*v.parts*first atIndex:0]; [e setBuffer:d offset:outs*4*first atIndex:1];
                        [e setBytes:&outs length:8 atIndex:2]; [e setBytes:&v.parts length:4 atIndex:3]; [e dispatchThreads:sz(s.M*r, many) threadsPerThreadgroup:sz(256)]; };
                    auto bind = [&](Enc e) {
                        [e setComputePipelineState:p]; [e setBuffer:w offset:0 atIndex:0]; [e setBuffer:v.x == "float" ? x : v.x == "half" ? xh : x8 offset:0 atIndex:1]; [e setBuffer:v.parts > 1 ? parts : d offset:0 atIndex:2];
                        [e setBytes:&a length:sizeof a atIndex:3]; [e setBuffer:ws offset:0 atIndex:4]; [e setBuffer:xs offset:0 atIndex:5]; [e setBuffer:xs offset:0 atIndex:6]; [e setBuffer:xs offset:0 atIndex:7]; [e setThreadgroupMemoryLength:tgm atIndex:0]; };
                    const MTLSize th = sz(32*v.G);
                    auto flat = [&](Enc e) { bind(e); [e dispatchThreadgroups:v.kind ? sz(a.tiles*v.parts, copies) : sz((stride*copies + 65535)/65536) threadsPerThreadgroup:th]; join(e, 0, copies); };
                    auto chain = [&](Enc e) { bind(e); for (int c = 0; c < copies; ++c) {   // one layer after the other
                        if (c) { [e memoryBarrierWithScope:MTLBarrierScopeBuffers]; if (v.parts > 1) bind(e); }
                        [e setBuffer:w offset:stride*c atIndex:0]; [e setBuffer:v.parts > 1 ? parts : d offset:outs*4*v.parts*c atIndex:2];
                        [e dispatchThreadgroups:v.kind ? sz(a.tiles*v.parts) : sz((stride + 65535)/65536) threadsPerThreadgroup:th]; join(e, c, 1); } };
                    trouble = "";
                    double worst = 0, square = 0; long bad = 0, n = 0;
                    auto check = [&] { if (v.kind) for (int c : {0, copies - 1}) for (int t = 0; t < std::max(r, 1); ++t) for (int m = 0; m < s.M; ++m) {
                        const float got = ((float *)d.contents)[outs*c + size_t(t)*s.M + m], want = v.T ? ref[size_t(t)*s.M + m] : sums[m];
                        const double z = std::fabs(got - want)/(span[m]*(v.T ? 1 : std::sqrt(s.K)) + 1e-30); if (!(z < .02)) ++bad; else { worst = std::max(worst, z); square += z*z; } ++n; } };
                    memset(d.contents, 0xff, outs*4*copies);
                    const Stat t = repeat(flat); check();
                    memset(d.contents, 0xff, outs*4*copies);
                    const Stat u = repeat(chain); check();
                    times(o, "us", 1e6/copies, t).d("chain_us", u.med*1e6/copies).d("chain_lo", u.lo*1e6/copies).d("chain_hi", u.hi*1e6/copies).d("gbs", size*copies/t.med/1e9)
                        .d("tmacs", double(s.K)*s.M*r*copies/t.med/1e12).d("mb", size/1e6).d("bad", bad).d("rms", n ? std::sqrt(square/n) : 0).d("worst", worst);
                    if (!trouble.empty()) o.t("error", trouble);
                    o.out();
                }
            }
        } }
    }
}

// ---------------------------------------------------------------- 2b. routed experts: gate and up IQ4_XS 2048 x 512, down Q4_K 512 x 2048, 1.70 MB each
// D distinct experts per layer, each needed by c rows. An expert's weights are read once per use; a use covers `T` rows.
static void experts() {
    const int E = 256, K = 2048, F = 512, L = full ? 24 : 12, tokens = 16, most = 64;
    const size_t up = size_t(F)*(K/256)*136, down = size_t(K)*(F/256)*144, ups = (up + 4095) & ~size_t(4095), downs = (down + 4095) & ~size_t(4095);
    Buf wu = buffer(ups*2*E), wd = buffer(downs*E), x = buffer(tokens*K*2);
    std::mt19937 rng(17); std::normal_distribution<float> normal;
    for (size_t i = 0; i < wu.length/4; ++i) ((uint32_t *)wu.contents)[i] = rng();
    for (size_t i = 0; i < wd.length/4; ++i) ((uint32_t *)wd.contents)[i] = rng();
    for (int m = 0; m < 2*E; ++m) for (size_t i = 0; i < up; i += 136) { const __fp16 v = 1e-4*(1 + (rng()%100)/50.); memcpy((char *)wu.contents + m*ups + i, &v, 2); }
    for (int m = 0; m < E; ++m) for (size_t i = 0; i < down; i += 144) { const __fp16 v[2] = {__fp16(1e-4*(1 + (rng()%100)/50.)), __fp16(8e-4*(1 + (rng()%100)/200.))}; memcpy((char *)wd.contents + m*downs + i, v, 4); }
    for (int i = 0; i < tokens*K; ++i) ((__fp16 *)x.contents)[i] = normal(rng);
    struct Arm { S name; Way u, d; int T; };   // T 0: all rows of an expert in one use
    std::vector<Arm> arms;
    for (int G : {4, 8}) arms.push_back({"matrix unit, one use per distinct expert, " + str(G) + " SIMD groups", {"", 2, 16, 32, 32, G, 0, "half", "half"}, {"", 2, 16, 32, 32, 4, 0, "half", "half"}, 0});
    for (int T : {1, 2, 4}) arms.push_back({"SIMD groups, one use per " + str(T) + " rows", {"", 1, T, 4, 32, 4, 0, "float", "half"}, {"", 1, T, 8, 32, 2, 0, "float", "half"}, T});
    std::vector<Job> jobs; for (auto & a : arms) { jobs.push_back(layerjob(4, a.u, true)); jobs.push_back(layerjob(3, a.d, true)); }
    build(jobs);
    for (auto & j : jobs) if (!j.p) { Row().t("s", "experts").t("error", j.error).out(); return; }
    Pipe glu = one(MERGE, "glu"); if (!glu) return;
    const size_t slots = most*4, line = slots*2*F*4;
    Buf ids = buffer(L*slots*2*4), dids = buffer(L*slots*4), list = buffer(L*slots*2*4*4), same = buffer(slots*4*4), g = buffer(line*2), h = buffer(line), o = buffer(size_t(L)*slots*K*4);
    for (int i = 0; i < int(slots*4); ++i) ((int *)same.contents)[i] = i;
    for (int D : full ? std::vector<int>{8, 14, 24, 38, 50, 60} : std::vector<int>{8, 24, 60}) for (int c : {1, 2, 4}) {
        // Routes: layer l uses D distinct experts, expert i serves c rows.
        std::vector<int> pick(L*D), rows(L*D*c);
        for (int l = 0; l < L; ++l) { std::vector<int> all(E); for (int i = 0; i < E; ++i) all[i] = i; std::shuffle(all.begin(), all.end(), rng);
            for (int i = 0; i < D; ++i) { pick[l*D + i] = all[i]; const int first = rng()%tokens; for (int k = 0; k < c; ++k) rows[(l*D + i)*c + k] = (first + 5*k)%tokens; } }
        for (size_t ai = 0; ai < arms.size(); ++ai) {
            const Arm & a = arms[ai];
            if (a.T && c%a.T) continue;
            const int T = a.T ? a.T : c, uses = D*c/T;
            for (int l = 0; l < L; ++l) for (int i = 0; i < uses; ++i) { const int e = pick[l*D + i*T/c];
                int * id = (int *)ids.contents + l*slots*2, * li = (int *)list.contents + l*slots*8;
                id[i] = 2*e; id[uses + i] = 2*e + 1; ((int *)dids.contents)[l*slots + i] = e;
                for (int t = 0; t < T; ++t) li[i*T + t] = li[(uses + i)*T + t] = rows[l*D*c + i*T + t]; }
            const LArgs u = {K, F, T, F/a.u.N, 2*uses, 0, 1, 0, up/F, ups, uint64_t(F*T)}, d = {F, K, T, K/a.d.N, uses, 0, 1, 0, down/K, downs, uint64_t(K*T)};
            const uint32_t cells = uses*T*F;
            auto tgm = [](const Way & w) { return size_t(w.G)*w.T*w.N*4; };
            auto go = [&](int parts) { return [&, parts](Enc e) { for (int l = 0; l < L; ++l) {
                for (int k = 4; k < 8; ++k) [e setBuffer:same offset:0 atIndex:k];
                if (parts & 1) {
                    [e setComputePipelineState:jobs[2*ai].p]; [e setBuffer:wu offset:0 atIndex:0]; [e setBuffer:x offset:0 atIndex:1]; [e setBuffer:g offset:0 atIndex:2]; [e setBytes:&u length:sizeof u atIndex:3];
                    [e setBuffer:ids offset:l*slots*8 atIndex:6]; [e setBuffer:list offset:l*slots*32 atIndex:7]; [e setThreadgroupMemoryLength:tgm(a.u) atIndex:0];
                    [e dispatchThreadgroups:sz(u.tiles, u.copies) threadsPerThreadgroup:sz(32*a.u.G)]; [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                    [e setComputePipelineState:glu]; [e setBuffer:g offset:0 atIndex:0]; [e setBuffer:h offset:0 atIndex:1]; [e setBytes:&cells length:4 atIndex:2]; [e dispatchThreads:sz(cells) threadsPerThreadgroup:sz(256)]; [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
                if (parts & 2) {
                    [e setComputePipelineState:jobs[2*ai + 1].p]; [e setBuffer:wd offset:0 atIndex:0]; [e setBuffer:h offset:0 atIndex:1]; [e setBuffer:o offset:l*slots*K*4 atIndex:2]; [e setBytes:&d length:sizeof d atIndex:3];
                    [e setBuffer:dids offset:l*slots*4 atIndex:6]; [e setBuffer:same offset:0 atIndex:7]; [e setThreadgroupMemoryLength:tgm(a.d) atIndex:0];
                    [e dispatchThreadgroups:sz(d.tiles, d.copies) threadsPerThreadgroup:sz(32*a.d.G)]; [e memoryBarrierWithScope:MTLBarrierScopeBuffers];
                }
            } }; };
            memset(o.contents, 0xff, o.length); trouble = "";
            const Stat t = repeat(go(3));
            long bad = 0; double worst = 0;
            for (int l : {0, L - 1}) for (int i : {0, uses/2, uses - 1}) for (int t = 0; t < T; ++t) {   // CPU reference for some uses, all 2,048 outputs
                const int e = ((int *)dids.contents)[l*slots + i], row = ((int *)list.contents)[l*slots*8 + i*T + t];
                std::vector<float> w(K), hid(F); const __fp16 * v = (const __fp16 *)x.contents + row*K;
                for (int f = 0; f < F; ++f) { double y[2] = {0, 0}; for (int m : {0, 1}) { cpu_row(4, (uint8_t *)wu.contents + (2*e + m)*ups + f*u.pitch, K, w.data()); for (int k = 0; k < K; ++k) y[m] += double(w[k])*v[k]; } hid[f] = y[0]/(1 + std::exp(-y[0]))*y[1]; }
                for (int n = 0; n < K; ++n) { cpu_row(3, (uint8_t *)wd.contents + e*downs + n*d.pitch, F, w.data()); double y = 0, z = 1e-30; for (int f = 0; f < F; ++f) { y += double(w[f])*hid[f]; z += double(w[f])*w[f]*hid[f]*hid[f]; }
                    const double err = std::fabs(((float *)o.contents)[l*slots*K + (i*T + t)*K + n] - y)/std::sqrt(z); worst = std::max(worst, err); if (!(err < .05)) ++bad; }
            }
            const Stat gu = repeat(go(1)), dn = repeat(go(2));
            Row r; r.t("s", "experts").t("way", a.name).d("distinct", D).d("rows_each", c).d("token_rows", D*c/8.).d("uses", uses);
            times(r, "us", 1e6/L, t).d("glu_us", gu.med*1e6/L).d("down_us", dn.med*1e6/L).d("floor_us", D*(2*up + down)/600e9*1e6).d("gbs", D*(2*up + down)*L/t.med/1e9).d("bad", bad).d("worst", worst);
            if (!trouble.empty()) r.t("error", trouble);
            r.out();
        }
    }
}

// ---------------------------------------------------------------- 3. memory
static const char * MEMORY = R"METAL(
struct Args { ulong mask, step, wrap; uint n, seed; };
template<typename T> inline uint fold(T v) { return v.x ^ v.y ^ v.z ^ v.w; }
template<> inline uint fold(uint v) { return v; }
template<> inline uint fold(ulong4 v) { ulong a = v.x ^ v.y ^ v.z ^ v.w; return uint(a) ^ uint(a >> 32); }
#define ID uint tg [[threadgroup_position_in_grid]], ushort th [[thread_index_in_threadgroup]], ushort nth [[threads_per_threadgroup]], ushort sg [[simdgroup_index_in_threadgroup]], ushort lane [[thread_index_in_simdgroup]]
// Sequential over the working set (mask + 1 elements), all threadgroups sweep the same set.
#define READ(name, T) kernel void name(device const T * p [[buffer(0)]], device uint * o [[buffer(1)]], constant Args & a [[buffer(2)]], ID) { \
    T v = T(0); ulong e = ulong(tg)*a.n; for (uint i = 0; i < a.n; ++i) v ^= p[((e + i)*nth + th) & a.mask]; if (fold(v) == a.seed) o[0] = 1; }
READ(read4, uint) READ(read16, uint4) READ(read32, ulong4)
kernel void read64(device const ulong4 * p [[buffer(0)]], device uint * o [[buffer(1)]], constant Args & a [[buffer(2)]], ID) {
    ulong4 v = 0; ulong e = ulong(tg)*a.n; for (uint i = 0; i < a.n; ++i) { const ulong k = 2*(((e + i)*nth + th) & (a.mask >> 1)); v ^= p[k] ^ p[k + 1]; } if (fold(v) == a.seed) o[0] = 1; }
// Every `step`-th uint4. After each trip through the set the start moves on by 64 bytes.
kernel void stride16(device const uint4 * p [[buffer(0)]], device uint * o [[buffer(1)]], constant Args & a [[buffer(2)]], ID) {
    uint4 v = 0; ulong e = ulong(tg)*a.n; for (uint i = 0; i < a.n; ++i) { const ulong k = ((e + i)*nth + th)*a.step; v ^= p[(k + k/(a.mask + 1)*4) & a.mask]; } if (fold(v) == a.seed) o[0] = 1; }
inline ulong mix(ulong x) { x ^= x >> 31; x *= 0x7fb5d329728ea185ul; x ^= x >> 27; x *= 0x81dadef4bc2dd44dul; return x ^ (x >> 33); }
// Each SIMD group reads random blocks of `step` KB, 1 KB per turn.
kernel void random32(device const ulong4 * p [[buffer(0)]], device uint * o [[buffer(1)]], constant Args & a [[buffer(2)]], ID) {
    ulong4 v = 0; const ulong me = (ulong(tg)*nth/32 + sg)*a.n;
    for (uint i = 0; i < a.n; ++i) { const ulong b = (mix(me + i + 1 + a.seed)*a.step*32) & a.mask; for (uint k = 0; k < a.step; ++k) v ^= p[b + k*32 + lane]; }
    if (fold(v) == a.seed) o[0] = 1; }
kernel void write16(device uint4 * p [[buffer(0)]], constant Args & a [[buffer(2)]], ID) { ulong e = ulong(tg)*a.n; for (uint i = 0; i < a.n; ++i) { const ulong k = ((e + i)*nth + th) & a.mask; p[k] = uint4(uint(k)*0x9e3779b9u + a.seed); } }
kernel void copy16(device const uint4 * p [[buffer(0)]], device uint4 * q [[buffer(1)]], constant Args & a [[buffer(2)]], ID) { ulong e = ulong(tg)*a.n; for (uint i = 0; i < a.n; ++i) { const ulong k = ((e + i)*nth + th) & a.mask; q[k] = p[k]; } }
kernel void local_read(device uint * o [[buffer(1)]], constant Args & a [[buffer(2)]], threadgroup uint4 * t [[threadgroup(0)]], ID) {
    for (uint i = th; i <= a.mask; i += nth) t[i] = i*a.seed; threadgroup_barrier(mem_flags::mem_threadgroup);
    uint4 v = 0; for (uint i = 0; i < a.n; ++i) v ^= t[(i*nth + th + (v.x & uint(a.step))) & uint(a.mask)]; o[tg & 255] = fold(v); }
kernel void local_stream(device uint * o [[buffer(1)]], constant Args & a [[buffer(2)]], threadgroup uint4 * t [[threadgroup(0)]], ID) {
    for (uint i = th; i <= a.mask; i += nth) t[i] = i*a.seed; threadgroup_barrier(mem_flags::mem_threadgroup);
    uint4 v = 0; for (uint i = 0; i < a.n; i += 4) { const uint k = i*nth + th; v ^= t[k & uint(a.mask)] ^ t[(k + nth) & uint(a.mask)] ^ t[(k + 2*nth) & uint(a.mask)] ^ t[(k + 3*nth) & uint(a.mask)]; } o[tg & 255] = fold(v); }
kernel void local_write(device uint * o [[buffer(1)]], constant Args & a [[buffer(2)]], threadgroup uint4 * t [[threadgroup(0)]], ID) {
    for (uint i = 0; i < a.n; ++i) t[(i*nth + th) & uint(a.mask)] = uint4(i + a.seed); threadgroup_barrier(mem_flags::mem_threadgroup); o[tg & 255] = fold(t[th]); }
kernel void chase(device const uint * p [[buffer(0)]], device uint * o [[buffer(1)]], constant Args & a [[buffer(2)]], uint tg [[threadgroup_position_in_grid]]) {
    uint k = p[(tg*7919u % uint(a.wrap))*32]; for (uint i = 0; i < a.n; ++i) k = p[k]; o[tg & 255] = k; }
)METAL";
struct MemArgs { uint64_t mask, step, wrap; uint32_t n, seed; };
static void memory() {
    std::map<S, Pipe> p;
    for (const char * f : {"read4", "read16", "read32", "read64", "stride16", "random32", "write16", "copy16", "local_read", "local_stream", "local_write", "chase"}) p[f] = one(MEMORY, f);
    for (auto & k : p) if (!k.second) return;
    const bool roomy = full && NSProcessInfo.processInfo.physicalMemory > 48e9;   // smaller machines stop at 2 GB
    const size_t GB = size_t(1) << 30, top = roomy ? 8*GB : 2*GB;
    Buf shared = buffer(top), priv = buffer(roomy ? 4*GB : GB, true), other = buffer(GB), o = buffer(4096);
    auto call = [&](const S & f, Buf b, Buf c, MemArgs a, size_t groups, int threads, size_t tgm = 0) {
        Pipe q = p[f];
        return [=](Enc e) { [e setComputePipelineState:q]; [e setBuffer:b offset:0 atIndex:0]; [e setBuffer:c offset:0 atIndex:1]; [e setBytes:&a length:sizeof a atIndex:2]; if (tgm) [e setThreadgroupMemoryLength:tgm atIndex:0];
            [e dispatchThreadgroups:sz(groups) threadsPerThreadgroup:sz(threads)]; }; };
    auto wash = [&](Buf b, size_t n) { gpu(call("write16", b, o, {n/16 - 1, 0, 0, 64, 7}, n/16/64/256, 256)); };
    wash(shared, top); wash(priv, priv.length); wash(other, GB);
    auto line = [&](const char * test, Row & r) -> Row & { return r.t("s", "memory").t("test", test); };
    // Working set, all cores share it. 256 threads x 16 bytes = 4 KB per turn, 64 KB per threadgroup.
    std::vector<size_t> sets; for (size_t s = 4096; s <= top; s *= 2) sets.push_back(s);
    if (!full) { std::vector<size_t> few; for (size_t i = 0; i < sets.size(); i += 2) few.push_back(sets[i]); sets = few; }
    for (int where : {0, 1}) for (size_t s : sets) {
        Buf b = where ? priv : shared; if (s > b.length || (!full && where && s < GB/4)) continue;
        const size_t bytes = std::max(GB, s);
        const Stat t = repeat(call("read16", b, o, {s/16 - 1, 0, 0, 16, 3}, bytes/65536, 256));
        Row r; line("read working set", r).t("buffer", where ? "private" : "shared").d("bytes", s); rate(r, "gbs", bytes/1e9, t).out();
    }
    // A working set of its own for every threadgroup is not possible to pin to a core, so L1 shows in the small shared sets and in the chase.
    for (auto & f : std::vector<std::pair<S, int>>{{"read4", 4}, {"read16", 16}, {"read32", 32}, {"read64", 64}}) for (size_t s : {size_t(65536), size_t(1) << 22, GB}) {
        const size_t groups = GB/(256*16*f.second);
        const Stat t = repeat(call(f.first, shared, o, {s/std::min(f.second, 32) - 1, 0, 0, 16, 3}, groups, 256));
        Row r; line("read access size", r).d("access", f.second).d("bytes", s); rate(r, "gbs", GB/1e9, t).out();
    }
    for (size_t step : {1, 2, 4, 8, 16, 32, 64, 256, 1024, 4096}) {
        const size_t count = 1 << 25;
        const Stat t = repeat(call("stride16", shared, o, {top/16 - 1, step, 0, 16, 3}, count/(256*16), 256));
        Row r; line("read stride", r).d("stride", step*16).d("bytes", top); rate(r, "gbs", count*16/1e9, t).d("gaccess", count/t.med/1e9).out();
    }
    for (size_t set : {size_t(64) << 20, top}) for (size_t kb : {1, 2, 4, 8, 16, 32, 64}) {
        const size_t bytes = GB/2, n = std::max<size_t>(1, 64/kb), groups = bytes/(n*kb*1024*4);
        const Stat t = repeat(call("random32", shared, o, {set/32 - 1, kb, 0, uint32_t(n), 5}, groups, 128));
        Row r; line("read random blocks", r).d("block", kb*1024).d("bytes", set); rate(r, "gbs", groups*n*kb*4096/1e9, t).out();
    }
    for (int groups : {1, 2, 4, 8, 10, 16, 20, 32, 40, 80, 160}) {   // few large threadgroups: about one per core
        const uint32_t n = std::max(1, 4096/std::max(groups, 8));
        const size_t bytes = size_t(groups)*n*1024*32;
        const Stat t = repeat(call("read32", shared, o, {GB/32 - 1, 0, 0, n, 3}, groups, 1024));
        Row r; line("read by threadgroups in flight", r).d("groups", groups).d("threads", 1024); rate(r, "gbs", bytes/1e9, t).out();
    }
    for (size_t s : {size_t(65536), size_t(1) << 20, size_t(1) << 23, size_t(1) << 25, size_t(1) << 28, GB}) for (int where : {0, 1}) {
        if (where && s != GB) continue;
        Stat t = repeat(call("write16", where ? priv : shared, o, {s/16 - 1, 0, 0, 16, 3}, GB/65536, 256));
        Row r; line("write", r).t("buffer", where ? "private" : "shared").d("bytes", s); rate(r, "gbs", GB/1e9, t).out();
        t = repeat(call("copy16", where ? priv : shared, other, {s/16 - 1, 0, 0, 16, 3}, GB/65536, 256));
        Row q; line("copy (bytes read + written)", q).t("buffer", where ? "private" : "shared").d("bytes", s); rate(q, "gbs", 2*GB/1e9, t).out();
    }
    for (const char * f : {"local_read", "local_stream", "local_write"}) for (size_t kb : {1, 4, 16, 32}) {
        const size_t groups = 640, n = 2048;
        const Stat t = repeat(call(f, shared, o, {kb*1024/16 - 1, 0, 0, uint32_t(n), 3}, groups, 256, kb*1024));
        Row r; line("threadgroup memory", r).t("name", f).d("bytes", kb*1024); rate(r, "gbs", double(groups)*n*256*16/1e9, t).out();
    }
    std::mt19937_64 rng(3);
    for (size_t s = 4096; s <= (full ? GB : size_t(1) << 28); s *= full ? 2 : 4) {   // random cycle over 128-byte lines
        const uint32_t lines = s/128; std::vector<uint32_t> order(lines);
        for (uint32_t i = 0; i < lines; ++i) order[i] = i;
        for (uint32_t i = lines - 1; i > 0; --i) std::swap(order[i], order[rng()%i]);
        uint32_t * v = (uint32_t *)shared.contents;
        for (uint32_t i = 0; i < lines; ++i) v[size_t(order[i])*32] = order[(i + 1)%lines]*32;
        const uint32_t n = std::clamp<uint32_t>(lines*2, 8192, 32768);
        for (int groups : {1, 40}) {
            const Stat t = repeat(call("chase", shared, o, {0, 0, lines, n, 0}, groups, 1), 5, 2);
            Row r; line("pointer chase", r).d("bytes", s).d("threads", groups); times(r, "ns", 1e9/n, t).out();
        }
    }
}

// ---------------------------------------------------------------- 4. overheads
static const char * SMALL = R"METAL(
kernel void nothing(device float * o [[buffer(0)]], uint i [[thread_position_in_grid]]) { if (i == 0xffffffffu) o[0] = 1; }
kernel void nothing2(device float * o [[buffer(0)]], uint i [[thread_position_in_grid]]) { if (i == 0xfffffffeu) o[1] = 1; }
kernel void touch(device float * o [[buffer(0)]], uint i [[thread_position_in_grid]]) { o[i] = o[i]*0.5f + 1; }
kernel void burn(device float * o [[buffer(0)]], constant uint & n [[buffer(1)]], uint i [[thread_position_in_grid]]) { float x = o[i]; for (uint k = 0; k < n; ++k) x = fma(x, 0.5f, 1.f); o[i] = x; }
)METAL";
static void overhead() {
    Pipe empty = one(SMALL, "nothing"), empty2 = one(SMALL, "nothing2"), touch = one(SMALL, "touch"), burn = one(SMALL, "burn");
    if (!empty || !empty2 || !touch || !burn) return;
    Buf o = buffer(size_t(1) << 25), args = buffer(64);
    memset(o.contents, 0, o.length);
    ((uint32_t *)args.contents)[0] = ((uint32_t *)args.contents)[1] = ((uint32_t *)args.contents)[2] = 1;
    auto say = [&](const char * test, const Stat & t, double n, int threads = 32) { Row r; r.t("s", "overhead").t("test", test).d("threads", threads); times(r, "us", 1e6/n, t).out(); };
    typedef std::function<void(Enc, int)> Step;
    auto many = [&](int n, bool concurrent, const Step & f) { return repeat([&](Enc e) { [e setComputePipelineState:empty]; [e setBuffer:o offset:0 atIndex:0]; for (int i = 0; i < n; ++i) f(e, i); }, 0, 2, concurrent); };
    const int n = 1000;
    const MTLSize t32 = sz(32);
    auto plain = [&](Enc e) { [e dispatchThreadgroups:sz(1) threadsPerThreadgroup:t32]; };
    say("empty dispatch, concurrent, no barrier", many(n, true, [&](Enc e, int) { plain(e); }), n);
    say("empty dispatch, serial encoder", many(n, false, [&](Enc e, int) { plain(e); }), n);
    say("empty dispatch + buffer scope barrier", many(n, true, [&](Enc e, int) { plain(e); [e memoryBarrierWithScope:MTLBarrierScopeBuffers]; }), n);
    say("empty dispatch + resource barrier", many(n, true, [&](Enc e, int) { plain(e); id<MTLResource> r[1] = {o}; [e memoryBarrierWithResources:r count:1]; }), n);
    say("empty dispatch, pipeline changed each time", many(n, true, [&](Enc e, int i) { [e setComputePipelineState:i & 1 ? empty2 : empty]; plain(e); }), n);
    say("empty dispatch, pipeline changed + barrier", many(n, true, [&](Enc e, int i) { [e setComputePipelineState:i & 1 ? empty2 : empty]; plain(e); [e memoryBarrierWithScope:MTLBarrierScopeBuffers]; }), n);
    say("empty dispatch, 128 bytes of setBytes + 4 buffers", many(n, true, [&](Enc e, int i) { char b[128] = {char(i)}; [e setBytes:b length:128 atIndex:1]; for (int k = 2; k < 6; ++k) [e setBuffer:o offset:256*(i%64) atIndex:k]; plain(e); }), n);
    say("indirect dispatch, no barrier", many(n, true, [&](Enc e, int) { [e dispatchThreadgroupsWithIndirectBuffer:args indirectBufferOffset:0 threadsPerThreadgroup:t32]; }), n);
    say("indirect dispatch + barrier", many(n, true, [&](Enc e, int) { [e dispatchThreadgroupsWithIndirectBuffer:args indirectBufferOffset:0 threadsPerThreadgroup:t32]; [e memoryBarrierWithScope:MTLBarrierScopeBuffers]; }), n);
    for (int groups : {40, 400}) for (int bar : {0, 1}) {
        Row r; const Stat t = many(300, true, [&](Enc e, int) { [e dispatchThreadgroups:sz(groups) threadsPerThreadgroup:t32]; if (bar) [e memoryBarrierWithScope:MTLBarrierScopeBuffers]; });
        r.t("s", "overhead").t("test", bar ? "empty threadgroups + barrier" : "empty threadgroups, no barrier").d("groups", groups); times(r, "us", 1e6/300, t).out();
    }
    // Encoder and command buffer changes: from the first start to the last end.
    for (int mode : {0, 1, 2}) {
        std::vector<double> v; const int m = 200;
        for (int k = -2; k < rounds; ++k) { @autoreleasepool {
            id<MTLCommandBuffer> first = nil, cb = nil;
            if (mode < 2) first = cb = [queue commandBufferWithUnretainedReferences];
            for (int i = 0; i < m; ++i) {
                if (mode == 2) { cb = [queue commandBufferWithUnretainedReferences]; if (!first) first = cb; }
                Enc e = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]; [e setComputePipelineState:empty]; [e setBuffer:o offset:0 atIndex:0]; plain(e); [e endEncoding];
                if (mode == 1) { id<MTLBlitCommandEncoder> b = [cb blitCommandEncoder]; [b fillBuffer:o range:NSMakeRange(0, 64) value:0]; [b endEncoding]; }
                if (mode == 2) [cb commit];
            }
            if (mode < 2) [cb commit];
            [cb waitUntilCompleted];
            if (k >= 0) v.push_back(cb.GPUEndTime - first.GPUStartTime);
        } }
        say(mode == 0 ? "encoder change (1 empty dispatch each)" : mode == 1 ? "compute + blit encoder pair" : "command buffer change, queued ahead", stat(v), m);
    }
    // Submit and wake-up, after different pauses. cpu clock and GPU clock are the same time base.
    uint32_t loops = 100;
    auto work = [&](Enc e) { [e setComputePipelineState:burn]; [e setBuffer:o offset:0 atIndex:0]; [e setBytes:&loops length:4 atIndex:1]; [e dispatchThreads:sz(1 << 18) threadsPerThreadgroup:sz(256)]; };
    for (int i = 0; i < 6; ++i) loops = std::clamp<double>(loops*300e-6/std::max(gpu(work), 1e-6), 1, 1e6);
    for (double pause : {0., 1e-3, 2e-3, 4e-3, 1e-2, 1e-1}) for (int how : {0, 1, 2}) {
        std::vector<double> start, wake, sched, length;
        id<MTLSharedEvent> ev = [dev newSharedEvent]; uint64_t tick = 0;
        const int turns = pause > .05 ? 9 : 41;
        for (int i = 0; i < turns; ++i) { @autoreleasepool {
            if (pause) usleep(pause*1e6);
            id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences]; Enc e = [cb computeCommandEncoder]; work(e); [e endEncoding];
            if (how == 2) [cb encodeSignalEvent:ev value:++tick];
            const double t = now(); [cb commit]; const double t1 = now();
            if (how == 0) [cb waitUntilCompleted]; else if (how == 1) while (cb.status < MTLCommandBufferStatusCompleted) {} else while (ev.signaledValue < tick) {}
            const double t2 = now(); [cb waitUntilCompleted];
            if (i) { start.push_back(cb.GPUStartTime - t); wake.push_back(t2 - cb.GPUEndTime); sched.push_back(t1 - t); length.push_back(cb.GPUEndTime - cb.GPUStartTime); }
        } }
        const char * ways[] = {"waitUntilCompleted", "spin on status", "spin on shared event"};
        const Stat a = stat(start), b = stat(wake), c = stat(sched), d = stat(length);
        Row().t("s", "overhead").t("test", "submit and wake").t("way", ways[how]).d("pause_ms", pause*1e3).d("commit_to_start_us", a.med*1e6).d("start_lo", a.lo*1e6).d("start_hi", a.hi*1e6)
            .d("end_to_cpu_us", b.med*1e6).d("end_lo", b.lo*1e6).d("end_hi", b.hi*1e6).d("commit_call_us", c.med*1e6).d("gpu_us", d.med*1e6).d("n", start.size()).out();
    }
    for (double pause : {2e-3, 5e-3, 2e-2, 1.}) {   // equal buffers of 300 us one after the other after a pause: how fast does the clock come back?
        std::vector<std::vector<double>> v;
        for (int k = 0; k < 5; ++k) { gpu(work); usleep(pause*1e6); std::vector<double> t; for (int i = 0; i < 60; ++i) t.push_back(gpu(work)*1e6); v.push_back(t); }
        std::vector<double> m; for (int i = 0; i < 60; ++i) { std::vector<double> c; for (auto & t : v) c.push_back(t[i]); m.push_back(stat(c).med); }
        Row().t("s", "overhead").t("test", "same work buffer by buffer after a pause").d("pause_ms", pause*1e3).d("us", m[0]).l("buffers", m).out();
    }
    {   // CPU signals an event, the waiting command buffer starts. And one GPU buffer signals the next.
        id<MTLSharedEvent> ev = [dev newSharedEvent]; std::vector<double> v, w; uint64_t tick = 0;
        for (int i = 0; i < 41; ++i) { @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences]; [cb encodeWaitForEvent:ev value:++tick]; Enc e = [cb computeCommandEncoder]; work(e); [e endEncoding]; [cb commit];
            usleep(300); const double t = now(); ev.signaledValue = tick; [cb waitUntilCompleted]; if (i) v.push_back(cb.GPUEndTime - t);
            id<MTLCommandBuffer> x = [queue commandBufferWithUnretainedReferences]; e = [x computeCommandEncoder]; work(e); [e endEncoding]; [x encodeSignalEvent:ev value:++tick]; [x commit];
            id<MTLCommandBuffer> y = [queue commandBufferWithUnretainedReferences]; [y encodeWaitForEvent:ev value:tick]; e = [y computeCommandEncoder]; work(e); [e endEncoding]; [y commit]; [y waitUntilCompleted];
            if (i) w.push_back(y.GPUEndTime - x.GPUEndTime);
        } }
        const double base = repeat(work, 15).med;
        for (auto & z : v) z -= base; for (auto & z : w) z -= base;
        say("shared event, CPU signal to GPU start (work of 300 us taken off)", stat(v), 1); say("shared event, GPU buffer to GPU buffer (work taken off)", stat(w), 1);
    }
    // k small kernels side by side against one after the other. Each keeps `groups` threadgroups busy for about 10 us.
    for (int groups : {8, 40, 160}) {
        uint32_t m = 100;
        auto small = [&](Enc e, int k, bool bar) { [e setComputePipelineState:burn]; [e setBytes:&m length:4 atIndex:1];
            for (int i = 0; i < 64; ++i) { [e setBuffer:o offset:size_t(i%k)*(1 << 20) atIndex:0]; [e dispatchThreadgroups:sz(groups) threadsPerThreadgroup:sz(256)]; if (bar || i%k == k - 1) [e memoryBarrierWithScope:MTLBarrierScopeBuffers]; } };
        for (int i = 0; i < 6; ++i) m = std::clamp<double>(m*10e-6/std::max(gpu([&](Enc e) { small(e, 1, true); })/64, 1e-7), 1, 1e6);
        for (int k : {1, 2, 4, 8}) { const Stat t = repeat([&](Enc e) { small(e, k, false); }); Row r; r.t("s", "overhead").t("test", "side by side").d("kernels", k).d("groups", groups); times(r, "us", 1e6/64, t).out(); }
    }
    for (int bar : {0, 1}) for (size_t threads = 1024; threads <= (1 << 20); threads *= full ? 2 : 4) {
        const int k = 100;
        const Stat t = repeat([&](Enc e) { [e setComputePipelineState:touch]; for (int i = 0; i < k; ++i) { [e setBuffer:o offset:size_t(i%8)*(1 << 22) atIndex:0]; [e dispatchThreads:sz(threads) threadsPerThreadgroup:sz(256)]; if (bar) [e memoryBarrierWithScope:MTLBarrierScopeBuffers]; } });
        Row r; r.t("s", "overhead").t("test", bar ? "small dispatch + barrier (4 bytes read and written per thread)" : "small dispatch, no barrier").d("threads", threads); times(r, "us", 1e6/k, t).d("per_ms", k/(t.med*1e3)).out();
    }
}

// ---------------------------------------------------------------- 5. arithmetic
static const char * ARITH = R"METAL(
struct Args { uint n; float a, b, c; };
kernel void op(device float * o [[buffer(0)]], constant Args & u [[buffer(1)]], device const float4 * start [[buffer(2)]], uint i [[thread_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const V a = V(ELT(u.a)), b = V(ELT(u.b)), c = V(ELT(u.c));
    V x[8]; for (ushort k = 0; k < 8; ++k) x[k] = c*V(ELT(0)) + V(start[(i*8 + k) & 32767]*float(SEED));
    for (uint n = 0; n < u.n; ++n) {
        #pragma clang loop unroll(full)
        for (ushort k = 0; k < 8; ++k) { thread V & v = x[k]; BODY; }
    }
    V s = x[0]; for (ushort k = 1; k < 8; ++k) s += x[k];
    o[i] = float(s.x) + float(s.y) + float(s.z) + float(s.w);
}
)METAL";
struct Op { S name, v, body; double per; const char * unit; double want; S seed = "1"; double a = .5, b = 1, c = 1; };   // per: operations per value of v
static std::vector<Op> ops() { return {
    {"FP32 multiply-add", "float4", "v = fma(v, a, b)", 4, "MAC", 2}, {"FP16 multiply-add", "half4", "v = fma(v, a, b)", 4, "MAC", 2}, {"BF16 multiply-add", "bfloat4", "v = v*a + b", 4, "MAC", 2},
    {"INT32 multiply-add", "int4", "v = v*a + b", 4, "MAC", NAN, "1000", 3, 1, 1}, {"INT16 multiply-add", "short4", "v = v*a + b", 4, "MAC", NAN, "1000", 3, 1, 1},
    {"INT8 dot into INT32 (via INT32)", "int4", "v += int4(as_type<char4>(v.x ^ int(n)))*int4(as_type<char4>(v.y + int(n)))", 4, "MAC", NAN, "1000", 3, 1, 1},
    {"INT8 dot into INT32 (via INT16)", "int4", "v += int4(short4(as_type<char4>(v.x ^ int(n)))*short4(as_type<char4>(v.y + int(n))))", 4, "MAC", NAN, "1000", 3, 1, 1},
    {"FP32 add", "float4", "v = v + b", 4, "op", NAN}, {"FP32 convert INT8 to FP32 + multiply", "float4", "v = float4(as_type<char4>(as_type<uint>(v.x) + n))*a", 4, "op", NAN},
    {"FP32 exp", "float4", "v = exp(v*a - b)", 4, "op", NAN}, {"FP16 exp", "half4", "v = exp(v*a - b)", 4, "op", NAN},
    {"FP32 sigmoid", "float4", "v = 1/(1 + exp(-v))", 4, "op", .659046}, {"FP16 sigmoid", "half4", "v = 1/(1 + exp(-v))", 4, "op", .659046},
    {"FP32 tanh", "float4", "v = tanh(v*a + b)", 4, "op", NAN}, {"FP32 divide", "float4", "v = a/v + b", 4, "op", 1.366025}, {"FP32 rsqrt", "float4", "v = rsqrt(v + b)", 4, "op", .754878},
    {"FP32 log", "float4", "v = log(v + 2) + b", 4, "op", NAN},
    {"simd_sum FP32", "float4", "v.x = simd_sum(v.x)*(a.x/16)", 1, "op", NAN}, {"simd_sum FP32x4", "float4", "v = simd_sum(v)*(a/16)", 4, "op", NAN}, {"simd_sum FP16x4", "half4", "v = simd_sum(v)*(a/16)", 4, "op", NAN}, {"simd_max FP32", "float4", "v.x = simd_max(v.x)*a.x + b.x", 1, "op", NAN},
    {"simd_shuffle FP32", "float4", "v.x = simd_shuffle(v.x, ushort((lane + n) & 31)) + b.x", 1, "op", NAN}, {"simd_shuffle FP32x4", "float4", "v = simd_shuffle(v, ushort((lane + n) & 31)) + b", 4, "op", NAN},
    {"simd_broadcast FP32", "float4", "v.x = simd_broadcast_first(v.x) + b.x", 1, "op", NAN}, {"simd_prefix_sum FP32", "float4", "v.x = simd_prefix_inclusive_sum(v.x)*(a.x/16)", 1, "op", NAN},
    {"softmax of 32 (max, exp, sum, divide)", "float4", "{ const float m = simd_max(v.x); const float e = exp(v.x - m); v.x = e/simd_sum(e); }", 1, "op", NAN},
}; }
static Job opjob(const Op & q) { Job j; j.source = ARITH; j.function = "op"; j.macros = {{"V", q.v}, {"BODY", q.body}, {"SEED", q.seed}, {"ELT", q.v.substr(0, q.v.size() - 1)}}; return j; }
struct OArgs { uint32_t n; float a, b, c; };
static void arith() {
    auto list = ops(); std::vector<Job> jobs; for (auto & q : list) jobs.push_back(opjob(q));
    build(jobs);
    Buf o = buffer(4 << 20), in = buffer(32768*16);
    std::mt19937 rng(5); for (int i = 0; i < 32768*4; ++i) ((float *)in.contents)[i] = .25f + (rng()%65536)/65536.f;
    const size_t threads = 1 << 18;
    for (size_t i = 0; i < list.size(); ++i) {
        const Op & q = list[i]; Row r; r.t("s", "arith").t("op", q.name).t("unit", S("T") + q.unit + "/s");
        if (!jobs[i].p) { r.t("error", jobs[i].error).out(); continue; }
        OArgs a = {200, float(q.a), float(q.b), float(q.c)};
        auto go = [&](Enc e) { [e setComputePipelineState:jobs[i].p]; [e setBuffer:o offset:0 atIndex:0]; [e setBytes:&a length:sizeof a atIndex:1]; [e setBuffer:in offset:0 atIndex:2]; [e dispatchThreads:sz(threads) threadsPerThreadgroup:sz(256)]; };
        for (int k = 0; k < 4; ++k) a.n = std::clamp<double>(a.n*3e-3/std::max(gpu(go), 1e-6), 20, 1e6);
        const Stat t = repeat(go);
        rate(r, "rate", double(threads)*a.n*8*q.per/1e12, t).d("loops", a.n);
        if (std::isfinite(q.want)) { long wrong = 0; for (size_t k = 0; k < threads; ++k) wrong += !(std::fabs(((float *)o.contents)[k] - 32*q.want) < .05*q.want); r.d("wrong", wrong); }
        r.out();
    }
}

// ---------------------------------------------------------------- 6. scaling with threadgroups in flight, burst and sustained load
struct Load { S name, unit; double work; size_t groups; std::function<void(Enc, size_t)> run; };   // work per threadgroup
static std::vector<Load> loads(bool layers) {
    static std::vector<Job> jobs;
    const Mat hh = {FMTS[0], 16, 32, 32, 0, 1, 0}, ii = {FMTS[1], 16, 32, 32, 0, 1, 0}, ht = {FMTS[0], 16, 64, 64, 1, 1, 0}, it = {FMTS[1], 16, 64, 64, 1, 1, 0};
    const Way tile = {"tile", 2, 16, 32, 32, 8, 0, "half", "half"};
    jobs = {matjob(hh, "probe", 8), matjob(ii, "probe", 8), matjob(ht, "probe", 8), matjob(it, "probe", 8), opjob(ops()[0]), opjob(ops()[1]), layerjob(5, tile)};
    jobs.push_back({"read32", {}, MEMORY, "read32"}); jobs.push_back({"write16", {}, MEMORY, "write16"});
    build(jobs);
    for (auto & j : jobs) if (!j.p) { Row().t("s", "error").t("name", j.name + j.function).t("error", j.error).out(); return {}; }
    const size_t GB = size_t(1) << 30;
    static Buf big = buffer(GB), o = buffer(4 << 20), sums = buffer(4 << 20), x = buffer(1 << 20), in = buffer(32768*16), d = buffer(size_t(256) << 20);
    std::vector<Load> v;
    for (int i = 0; i < 32768*4; ++i) ((float *)in.contents)[i] = .25f + (i*7919%65536)/65536.f;
    gpu([&](Enc e) { MemArgs a = {GB/16 - 1, 0, 0, 64, 7}; [e setComputePipelineState:jobs[8].p]; [e setBuffer:big offset:0 atIndex:0]; [e setBytes:&a length:sizeof a atIndex:2]; [e dispatchThreadgroups:sz(4096) threadsPerThreadgroup:sz(256)]; });
    const char * names[] = {"matrix half*half 16x32x32 registers", "matrix int8*int8 16x32x32 registers", "matrix half*half 16x64x64 threadgroup", "matrix int8*int8 16x64x64 threadgroup"};
    for (int i = 0; i < 4; ++i) {
        const Mat m = i == 0 ? hh : i == 1 ? ii : i == 2 ? ht : it; const double unit = double(m.M)*m.N*m.K;
        const MArgs a = {int(64e6/unit), 0, 1}; Pipe p = jobs[i].p; const size_t tgm = m.src ? size_t((m.M*m.K + m.N*m.K)*m.f.lb) + 32 : 16;
        v.push_back({names[i], "TMAC/s", unit*a.reps*8/1e12, 640, [=](Enc e, size_t g) { [e setComputePipelineState:p]; for (int k = 0; k < 3; ++k) [e setBuffer:o offset:0 atIndex:k]; [e setBuffer:sums offset:0 atIndex:3];
            [e setBytes:&a length:sizeof a atIndex:4]; [e setThreadgroupMemoryLength:tgm atIndex:0]; [e dispatchThreadgroups:sz(g) threadsPerThreadgroup:sz(256)]; }});
    }
    for (int i = 0; i < 2; ++i) { const OArgs a = {1000, .5, 1, 1}; Pipe p = jobs[4 + i].p;
        v.push_back({i ? "FP16 multiply-add" : "FP32 multiply-add", "TMAC/s", 1024.*a.n*32/1e12, 160, [=](Enc e, size_t g) { [e setComputePipelineState:p]; [e setBuffer:o offset:0 atIndex:0]; [e setBytes:&a length:sizeof a atIndex:1]; [e setBuffer:in offset:0 atIndex:2]; [e dispatchThreadgroups:sz(g) threadsPerThreadgroup:sz(1024)]; }}); }
    { const MemArgs a = {GB/32 - 1, 0, 0, 128, 3}; Pipe p = jobs[7].p;
        v.push_back({"memory read", "GB/s", 1024.*128*32/1e9, 640, [=](Enc e, size_t g) { [e setComputePipelineState:p]; [e setBuffer:big offset:0 atIndex:0]; [e setBuffer:o offset:0 atIndex:1]; [e setBytes:&a length:sizeof a atIndex:2]; [e dispatchThreadgroups:sz(g) threadsPerThreadgroup:sz(1024)]; }}); }
    if (layers) { Pipe p = jobs[6].p; const size_t pitch = 8*176, stride = pitch*12288;   // Q5_K 2048 x 12288 at 16 rows, g threadgroups share all tiles
        v.push_back({"Q5_K layer 2048x12288, 16 rows", "layers/s", 0, 640, [=](Enc e, size_t g) { const LArgs a = {2048, 12288, 16, 384, 16, int(g), 1, 0, pitch, stride, 12288*32};
            [e setComputePipelineState:p]; [e setBuffer:big offset:0 atIndex:0]; [e setBuffer:x offset:0 atIndex:1]; [e setBuffer:d offset:0 atIndex:2]; [e setBytes:&a length:sizeof a atIndex:3]; for (int k = 4; k < 8; ++k) [e setBuffer:x offset:0 atIndex:k];
            [e setThreadgroupMemoryLength:32768/2 atIndex:0]; [e dispatchThreadgroups:sz(g) threadsPerThreadgroup:sz(256)]; }}); }
    return v;
}
static void scaling() {
    for (auto & l : loads(true)) for (int g : full ? std::vector<int>{1, 2, 3, 4, 6, 8, 10, 12, 14, 16, 17, 18, 20, 24, 28, 32, 36, 40, 48, 60, 80, 120, 160, 240, 320, 640} : std::vector<int>{1, 2, 4, 8, 10, 16, 20, 30, 40, 80, 160, 320}) {
        const Stat t = repeat([&](Enc e) { l.run(e, g); });
        Row r; r.t("s", "scaling").t("load", l.name).t("unit", l.unit).d("groups", g); rate(r, "rate", l.work ? l.work*g : 16, t).out();
    }
}
static void sustain() {
    const double burst = 1, hold = full ? 30 : 10;
    auto list = loads(false);
    for (int i : full ? std::vector<int>{2, 3, 4, 6} : std::vector<int>{2, 6}) {
        if (i >= (int)list.size()) return;
        auto & l = list[i];
        if (!filter.empty() && l.name.find(filter) == S::npos) continue;
        size_t g = l.groups; double t = 0;
        for (int k = 0; k < 4; ++k) { t = gpu([&](Enc e) { l.run(e, g); }); g = std::clamp<size_t>(g*4e-3/std::max(t, 1e-6), 40, 100000); }
        for (double span : {burst, hold}) {
            usleep(4000000);
            const int depth = 3; std::vector<id<MTLCommandBuffer>> cbs; std::vector<double> at, rates;
            const double t0 = now(); double first = 0; dispatch_semaphore_t room = dispatch_semaphore_create(depth);
            while (now() - t0 < span) { @autoreleasepool {
                dispatch_semaphore_wait(room, DISPATCH_TIME_FOREVER);
                id<MTLCommandBuffer> cb = [queue commandBufferWithUnretainedReferences]; Enc e = [cb computeCommandEncoder]; l.run(e, g); [e endEncoding];
                [cb addCompletedHandler:^(id<MTLCommandBuffer>) { dispatch_semaphore_signal(room); }]; [cb commit]; cbs.push_back(cb);
            } }
            [cbs.back() waitUntilCompleted];
            first = cbs[0].GPUStartTime;
            // Buffers of one queue overlap on the GPU, so the rate is the work finished per time, not work / length of a buffer.
            double before = first;
            for (auto cb : cbs) { at.push_back(cb.GPUEndTime - first); rates.push_back(l.work*g/std::max(cb.GPUEndTime - before, 1e-9)); before = std::max(before, cb.GPUEndTime); }
            std::vector<double> bins; const double w = span > 5 ? 1 : .05;
            for (int b = 0; b*w < span; ++b) { double from = 0, to = 0; int many = 0;   // from the last buffer that ends before the window to the last one inside it
                for (size_t k = 0; k < at.size(); ++k) { if (at[k] < b*w) from = std::max(from, at[k]); else if (at[k] < (b + 1)*w) { to = std::max(to, at[k]); ++many; } }
                if (many) bins.push_back(l.work*g*many/(to - from)); }
            std::vector<double> begin(rates.begin(), rates.begin() + std::min<size_t>(rates.size(), 25));
            Row().t("s", "sustain").t("load", l.name).t("unit", l.unit).d("seconds", span).d("bin", w).d("buffer_ms", 1e3*(cbs.back().GPUEndTime - cbs.back().GPUStartTime)).d("median", stat(bins).med).l("first_buffers", begin).l("bins", bins).out();
        }
    }
}

int main(int argc, char ** argv) { @autoreleasepool {
    const S section = argc > 1 ? argv[1] : "info";
    full = argc > 2 && !strcmp(argv[2], "full");
    filter = argc > 3 ? argv[3] : "";
    rounds = full ? 7 : 5;
    dev = MTLCreateSystemDefaultDevice(); queue = [dev newCommandQueue];
    if ([dev respondsToSelector:@selector(setShouldMaximizeConcurrentCompilation:)]) dev.shouldMaximizeConcurrentCompilation = YES;
    if (section == "info") {
        long cores = 0; FILE * f = popen("ioreg -rc AGXAccelerator -d 1 | awk -F'= ' '/gpu-core-count/{print $2}'", "r"); char b[64] = ""; if (f) { if (fgets(b, 64, f)) cores = atol(b); pclose(f); }
        Row().t("s", "info").t("device", dev.name.UTF8String).d("gpu_cores", cores).t("os", NSProcessInfo.processInfo.operatingSystemVersionString.UTF8String).d("memory_gb", NSProcessInfo.processInfo.physicalMemory/1e9)
            .d("tgmem", dev.maxThreadgroupMemoryLength).d("max_buffer_gb", dev.maxBufferLength/1e9).d("working_set_gb", dev.recommendedMaxWorkingSetSize/1e9).d("cpus", NSProcessInfo.processInfo.activeProcessorCount).out();
        layout("half", "half", "float", true); layout("bfloat", "bfloat", "float", true); layout("float", "float", "float", true); layout("float", "half", "float", true); layout("float", "float", "float", true, true); layout("float", "half", "float", true, true); layout("int8_t", "int8_t", "int", true); layout("half", "int8_t", "float", true);
    }
    else if (section == "matrix") matrix(); else if (section == "layer") layer(); else if (section == "experts") experts(); else if (section == "memory") memory(); else if (section == "overhead") overhead();
    else if (section == "arith") arith(); else if (section == "scaling") scaling(); else if (section == "sustain") sustain();
    else { fprintf(stderr, "unknown section\n"); return 1; }
} }
