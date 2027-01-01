// t_muse_feed CORE TENSORS ROWS...: muse.feed with real weights against the processor, and its time beside today's steps and pure reading.
// Up to 128 rows. STOCK=ggml-metal.metal (llama.cpp's kernels in one file) adds the steps of a prompt as llama.cpp does them, for comparison.
// CORE: metalport/gguf/core. TENSORS: a file with lines "name type shape file offset". COMPILE=1 only makes the kernels.
// Build: clang++ -O2 -std=c++17 -fobjc-arc -framework Foundation -framework Metal t_muse_feed.mm CORE/muse/feed.mm
#include "../../../metalport/gguf/core/muse.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <fcntl.h>
#include <fstream>
#include <random>
#include <unistd.h>
using namespace core;
namespace core {
std::vector<Way> & ways() { static std::vector<Way> v; return v; }
Register::Register(Way w) { ways().push_back(std::move(w)); }
std::vector<Order> & orders() { static std::vector<Order> v; return v; }
struct Engine { id<MTLDevice> device; std::vector<id<MTLLibrary>> libraries; std::map<std::string, id<MTLComputePipelineState>> made; id<MTLBuffer> check; int rows = 0; std::string only;      // only: this step alone
    id<MTLComputePipelineState> pipe(const char * f) {
        auto & p = made[std::string(f) + "/" + std::to_string(rows)]; if (p) return p;
        NSError * e = nil; MTLFunctionConstantValues * v = [MTLFunctionConstantValues new]; [v setConstantValue:&rows type:MTLDataTypeInt atIndex:0];
        for (id<MTLLibrary> l : libraries) if ([l.functionNames containsObject:@(f)]) { id<MTLFunction> g = [l newFunctionWithName:@(f) constantValues:v error:&e]; p = g ? [device newComputePipelineStateWithFunction:g error:&e] : nil; }
        if (!p) { printf("%s: %s\n", f, e.localizedDescription.UTF8String); exit(1); } return p; } };
void Encoder::step(const char * name, const char * f, std::initializer_list<Span> spans, MTLSize g, MTLSize t, const void * bytes, size_t size) {
    if (!engine->only.empty() && engine->only != name) return;
    id<MTLComputePipelineState> p = engine->pipe(f); if (p.maxTotalThreadsPerThreadgroup < t.width) { printf("%s: %lu threads at most\n", f, p.maxTotalThreadsPerThreadgroup); exit(1); }
    [enc setComputePipelineState:p]; [enc setBuffer:engine->check offset:0 atIndex:0]; int i = 1; for (auto & s : spans) [enc setBuffer:s.buffer offset:s.at atIndex:i++]; if (size) [enc setBytes:bytes length:size atIndex:30];
    [enc dispatchThreadgroups:g threadsPerThreadgroup:t]; ++steps; open = true; }
void Encoder::wait() { if (open) { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; ++waits; } open = false; }
}
static void each(size_t n, void (^f)(size_t)) { dispatch_apply(n, dispatch_get_global_queue(0, 0), f); }
// The order q4.tiles16: where the 4-bit code of (output, input) is. Byte of a matrix with K inputs, and whether it is the upper half.
static std::pair<size_t, bool> place(int K, int m, int k) {
    const int lane = [](int fm, int fn) { return ((fm & 3) << 1) | ((fm & 4) << 2) | ((fn >> 1) & 1) | ((fn & 4) << 1); }(m%8, k%32/4), word = m%16/8*2 + k%64/32, code = k%4 + k/4%2*4;
    return {size_t(m/16*(K/256) + k/256)*2048 + k%256/64*512 + lane*16 + word*4 + code/2, code%2};
}
constexpr int MOST = 128;      // rows
struct MM { int32_t ne00, ne02; uint64_t nb01, nb02, nb03; int32_t ne12; uint64_t nb10, nb11, nb12, nb13; int32_t ne0, ne1; int16_t r2, r3; };      // what llama.cpp's prompt kernel gets
struct Mat { int K, M; std::vector<uint8_t> file; Tensor tiles, compact; };
static void order(id<MTLDevice> dev, Mat & w) {
    const int K = w.K, M = w.M, blocks = K/256; const size_t pitch = blocks*144ul, size = pitch/144*132*M; w.tiles.type = w.compact.type = "Q4_K"; w.tiles.order = "q4.tiles16"; w.compact.order = "compact";
    w.tiles.data.buffer = [dev newBufferWithLength:size options:0]; w.compact.data.buffer = [dev newBufferWithLength:size options:0];
    uint8_t * T = (uint8_t *) w.tiles.data.buffer.contents, * C = (uint8_t *) w.compact.data.buffer.contents; const uint8_t * F = w.file.data();
    each(M/16, ^(size_t i) { for (int m = int(i)*16; m < int(i)*16 + 16; ++m) for (int b = 0; b < blocks; ++b) {
        const uint8_t * from = F + m*pitch + b*144; __fp16 d[2]; memcpy(d, from, 4); const __fp16 two[2] = {__fp16(float(d[0])*(from[4] & 63)), __fp16(float(d[1])*(from[8] & 63))}, rest[2] = {two[0], __fp16(7.5*double(two[0]) - double(d[1])*(from[8] & 63))};
        uint8_t * to = C + m*pitch/144*132; memcpy(to + b*128, from + 16, 128); memcpy(to + blocks*128 + 4*b, two, 4); memcpy(T + size_t(M/16*blocks)*2048 + ((i*blocks + b)*16 + m%16)*4, rest, 4);
        for (int k = 0; k < 256; ++k) { const int c = from[16 + k/64*32 + k%32] >> (k%64/32*4) & 15; const auto at = place(K, m, 256*b + k); T[at.first] |= c << (at.second ? 4 : 0); } } });
}
static std::vector<float> plain(const Mat & w) {       // as FP32, straight from the file
    std::vector<float> v(size_t(w.K)*w.M); float * V = v.data(); const uint8_t * F = w.file.data(); const int K = w.K;
    each(w.M, ^(size_t m) { for (int k = 0; k < K; ++k) { const uint8_t * b = F + (m*(K/256) + k/256)*144; __fp16 d[2]; memcpy(d, b, 4); V[m*K + k] = float(d[0])*(b[4] & 63)*(b[16 + k%256/64*32 + k%32] >> (k%64/32*4) & 15) - float(d[1])*(b[8] & 63); } });
    return v;
}
static std::vector<double> times(const Mat & w, const std::vector<double> & x, int N) {
    const std::vector<float> v = plain(w); std::vector<double> y(size_t(w.M)*N); const float * V = v.data(); const double * X = x.data(); double * Y = y.data(); const int K = w.K, M = w.M;
    each(M, ^(size_t m) { for (int n = 0; n < N; ++n) { double s = 0; for (int k = 0; k < K; ++k) s += double(V[m*K + k])*X[size_t(n)*K + k]; Y[size_t(n)*M + m] = s; } });
    return y;
}
int main(int argc, char ** argv) { @autoreleasepool {
    NSError * e = nil; Engine en; en.device = MTLCreateSystemDefaultDevice(); id<MTLCommandQueue> q = [en.device newCommandQueue]; printf("%s\n", en.device.name.UTF8String);
    const std::string dir = argv[1]; std::vector<int> rows; for (int i = 3; i < argc; ++i) rows.push_back(atoi(argv[i])); auto text = [&](const std::string & f) { return [NSString stringWithContentsOfFile:@(f.c_str()) encoding:NSUTF8StringEncoding error:nil]; };
    for (const std::string & f : {dir + "/muse/feed.metal", std::string(getenv("TODAY") ? getenv("TODAY") : "validation/gguf/core/t_muse_feed.metal")}) { MTLCompileOptions * o = [MTLCompileOptions new]; if (getenv("METAL30")) o.languageVersion = MTLLanguageVersion3_0; NSString * s = text(f); if (!s) { printf("no %s\n", f.c_str()); return 1; } id<MTLLibrary> l = [en.device newLibraryWithSource:[NSString stringWithFormat:@"%@\n#line 1\n%@", text(dir + "/core.metal"), s] options:o error:&e]; if (!l) { printf("%s\n", e.localizedDescription.UTF8String); return 1; } en.libraries.push_back(l); }
    struct Sizes { int K, M; }; const size_t GATE = 0, UP = 4ul*MOST*muse::INNER, GLU = 2*UP, HALF = 3*UP, STEP = HALF + UP/2, SUMS = STEP + MOST*4;
    ways().push_back({"muse.feed", "today", false, 1, 16, false, {}, {"then_inputs", "then_swiglu", "then_product_8", "then_product_16"}, nullptr, muse::steps([=](Encoder & c, const muse::Layer & l, const muse::Places & p, int n) {
        const char * f = n > 8 ? "then_product_16" : "then_product_8"; const MTLSize t = MTLSizeMake(256, 1, 1); const Span s = p.scratch; const Sizes a = {muse::WIDTH, muse::INNER}, b = {muse::INNER, muse::WIDTH};
        c.step("inputs of gate and up", "then_inputs", {p.input, s + HALF, s + STEP, s + SUMS}, MTLSizeMake(n, 1, 1), t, a); c.wait();
        c.step("gate and up", f, {l["then_gate"].data, s + HALF, s + GATE, s + STEP, s + SUMS}, MTLSizeMake(muse::INNER/16, 1, 1), t, a); c.step("gate and up", f, {l["then_up"].data, s + HALF, s + UP, s + STEP, s + SUMS}, MTLSizeMake(muse::INNER/16, 1, 1), t, a); c.wait();
        c.step("swiglu", "then_swiglu", {s + GATE, s + UP, s + GLU}, n*muse::INNER/256, 256); c.wait();
        c.step("inputs of down", "then_inputs", {s + GLU, s + HALF, s + STEP, s + SUMS}, MTLSizeMake(n, 1, 1), t, b); c.wait();
        c.step("down", f, {l["then_down"].data, s + HALF, p.owed, s + STEP, s + SUMS}, MTLSizeMake(muse::WIDTH/16, 1, 1), t, b); }), 0});
    ways().push_back({"muse.feed", "only reading", false, 1, 16, false, {}, {"only_read"}, nullptr, muse::steps([](Encoder & c, const muse::Layer & l, const muse::Places & p, int) {
        const Sizes a = {muse::WIDTH, muse::INNER}, b = {muse::INNER, muse::WIDTH}; const MTLSize t = MTLSizeMake(256, 1, 1);
        c.step("gate and up", "only_read", {l["ffn_gate"].data, p.scratch}, MTLSizeMake(muse::INNER/16, 1, 1), t, a); c.step("gate and up", "only_read", {l["ffn_up"].data, p.scratch}, MTLSizeMake(muse::INNER/16, 1, 1), t, a); c.wait(); c.step("down", "only_read", {l["ffn_down"].data, p.scratch}, MTLSizeMake(muse::WIDTH/16, 1, 1), t, b); }), 0});
    if (getenv("STOCK")) {
        id<MTLLibrary> l = [en.device newLibraryWithSource:text(getenv("STOCK")) options:nil error:&e]; if (!l) { printf("%s\n", e.localizedDescription.UTF8String); return 1; }
        ways().push_back({"muse.feed", "llama.cpp", false, 17, MOST, false, {}, {}, nullptr, muse::steps([=](Encoder & c, const muse::Layer & l_, const muse::Places & p, int n) {
            static std::map<int, id<MTLComputePipelineState>> made; const Span s = p.scratch; const size_t V = 4ul*MOST*muse::INNER;
            auto product = [&](const char * step, const char * w, int K, int M, Span x, Span y) { if (!c.engine->only.empty() && c.engine->only != step) return; auto & pipe = made[n*2 + (K == muse::INNER)];
                if (!pipe) { NSError * e = nil; MTLFunctionConstantValues * v = [MTLFunctionConstantValues new]; bool no = false, edge = M%64 || n%32; short one = 1; [v setConstantValue:&no type:MTLDataTypeBool atIndex:700]; [v setConstantValue:&edge type:MTLDataTypeBool atIndex:701]; for (int i : {2, 3, 4, 5}) [v setConstantValue:&one type:MTLDataTypeShort atIndex:700 + i];
                    id<MTLFunction> f = [l newFunctionWithName:@"kernel_mul_mm_q4_K_f32" constantValues:v error:&e]; pipe = f ? [c.engine->device newComputePipelineStateWithFunction:f error:&e] : nil; if (!pipe) { printf("llama.cpp: %s\n", e.localizedDescription.UTF8String); exit(1); } }
                const uint64_t row = K/256*144ul, in = 4ul*K; const MM a = {K, 1, row, row*M, row*M, 1, 4, in, in*n, in*n, M, n, 1, 1}; [c.enc setComputePipelineState:pipe]; [c.enc setBytes:&a length:sizeof a atIndex:0]; int i = 1; for (const Span & b : {l_[w].data, x, y}) [c.enc setBuffer:b.buffer offset:b.at atIndex:i++];
                [c.enc setThreadgroupMemoryLength:8192 atIndex:0]; [c.enc dispatchThreadgroups:MTLSizeMake((n + 31)/32, (M + 63)/64, 1) threadsPerThreadgroup:MTLSizeMake(32, 4, 1)]; ++c.steps; c.open = true; };
            product("gate and up", "file_gate", muse::WIDTH, muse::INNER, p.input, s); product("gate and up", "file_up", muse::WIDTH, muse::INNER, p.input, s + V); c.wait();
            c.step("swiglu", "then_swiglu", {s, s + V, s + 2*V}, n*muse::INNER/256, 256); c.wait();
            product("down", "file_down", muse::INNER, muse::WIDTH, s + 2*V, p.owed); }), 0});
    }
    if (getenv("COMPILE")) { for (auto & w : ways()) for (int n : rows) { if (n < w.from || n > w.to) continue; en.rows = n; for (auto & f : w.functions) if (en.pipe(f.c_str()).maxTotalThreadsPerThreadgroup < 256) printf("%s: too few threads\n", f.c_str()); } printf("compiles\n"); return 0; }
    // Four layers. For the order's `place` above: it is checked because the kernel's results have to be right.
    const int picked[] = {0, 17, 34, 51}; std::map<std::string, Mat> mats; std::vector<float> norm(muse::WIDTH); std::ifstream f(argv[2]); std::string n, t, d, p; size_t o;
    while (f >> n >> t >> d >> p >> o) { int l; char part[32]; if (sscanf(n.c_str(), "blk.%d.ffn_%31[a-z].weight", &l, part) != 2 || std::find(picked, picked + 4, l) == picked + 4) continue;
        const int h = open(p.c_str(), O_RDONLY); if (!strcmp(part, "norm")) { if (l == 51 && pread(h, norm.data(), 4*norm.size(), o) != ssize_t(4*norm.size())) return 1; close(h); continue; }
        Mat m; sscanf(d.c_str(), "%dx%d", &m.K, &m.M); m.file.resize(m.K/256*144ul*m.M); if (t != "12" || pread(h, m.file.data(), m.file.size(), o) != ssize_t(m.file.size())) { printf("cannot use %s\n", n.c_str()); return 1; } close(h); order(en.device, m); mats[std::to_string(l) + part] = std::move(m); }
    std::vector<muse::Layer> layers; for (int l : picked) { muse::Layer a; a.number = l; for (const char * k : {"gate", "up", "down"}) { const Mat & m = mats.at(std::to_string(l) + k); a.weights[std::string("ffn_") + k] = m.tiles; a.weights[std::string("then_") + k] = m.compact; Tensor file; file.type = "Q4_K"; file.data.buffer = [en.device newBufferWithBytes:m.file.data() length:m.file.size() options:0]; a.weights[std::string("file_") + k] = file; } layers.push_back(a); }
    { Chip c; c.matrices = true; if (!ways()[0].fits(c, layers[0])) { printf("does not fit\n"); return 1; } }
    std::mt19937 g(1); std::normal_distribution<float> nd; auto room = [&](size_t s) { return Span{[en.device newBufferWithLength:s options:0], 0}; };
    muse::Places P; P.input = room(MOST*muse::WIDTH*4); P.input16 = room(MOST*muse::WIDTH*2); P.factor = room(MOST*4); P.sums = room(MOST*26*4); P.owed = room(MOST*muse::WIDTH*4); P.scratch = room(4*Places::SCRATCH); en.check = [en.device newBufferWithLength:sizeof(Check) options:0];
    float * in = (float *) P.input.buffer.contents; __fp16 * half = (__fp16 *) P.input16.buffer.contents; std::vector<double> x(MOST*size_t(muse::WIDTH));
    for (int r = 0; r < MOST; ++r) { double sq = 0, top = 0; for (int i = 0; i < muse::WIDTH; ++i) { in[r*muse::WIDTH + i] = nd(g); sq += in[r*muse::WIDTH + i]*in[r*muse::WIDTH + i]; } for (int i = 0; i < muse::WIDTH; ++i) { float & v = in[r*muse::WIDTH + i]; v = v/std::sqrt(sq/muse::WIDTH)*norm[i]; x[r*size_t(muse::WIDTH) + i] = v; top = std::max<double>(top, std::abs(v)); }
        const float step = std::exp2(std::ceil(std::log2(top))); ((float *) P.factor.buffer.contents)[r] = step; for (int b = 0; b < 26; ++b) { float s = 0; for (int i = 0; i < 256; ++i) s += float(half[r*muse::WIDTH + 256*b + i] = in[r*muse::WIDTH + 256*b + i]/step); ((float *) P.sums.buffer.contents)[r*26 + b] = s; } }
    std::vector<double> y = times(mats.at("51gate"), x, MOST), u = times(mats.at("51up"), x, MOST); double most = 0; for (size_t i = 0; i < y.size(); ++i) { y[i] = y[i]/(1 + std::exp(-y[i]))*u[i]; most = std::max(most, std::abs(y[i])); } const std::vector<double> right = times(mats.at("51down"), y, MOST); printf("largest value of silu(gate)*up with these inputs: %.3g\n", most);
    bool bad = false;
    for (int T : rows) { en.rows = T; *(Check *) en.check.contents = {uint32_t(T)}; std::map<std::string, std::vector<double>> time; const std::vector<std::string> parts = {"", "inputs of gate and up", "gate and up", "swiglu", "inputs of down", "down"};
        for (int rep = 0; rep < 14; ++rep) for (auto & w : ways()) for (auto & part : parts) @autoreleasepool { if (T < w.from || T > w.to) continue; en.only = part; id<MTLCommandBuffer> cb = [q commandBuffer]; Encoder c; c.engine = &en; c.enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
            if (!rep && part.empty()) memset(P.owed.buffer.contents, 0, P.owed.buffer.length);
            for (int turn = 0; turn < 2; ++turn) for (auto & l : layers) { w.encode(c, l, P, T); c.wait(); } [c.enc endEncoding]; [cb commit]; [cb waitUntilCompleted]; if (cb.error) { printf("%s\n", cb.error.localizedDescription.UTF8String); return 1; }
            if (rep && c.steps) time[std::string(w.name) + "|" + part].push_back((cb.GPUEndTime - cb.GPUStartTime)*1e6/8);
            else if (!rep && part.empty() && strcmp(w.name, "only reading")) { const float * a = (const float *) P.owed.buffer.contents; double far = 0, sq = 0, off = 0; for (size_t i = 0; i < size_t(T)*muse::WIDTH; ++i) { const double z = std::abs(a[i] - right[i]); far = z <= far ? far : z; sq += right[i]*right[i]; off += z*z; }
                const double rms = std::sqrt(sq/T/muse::WIDTH), error = std::sqrt(off/T/muse::WIDTH)/rms; const bool ok = w.error == 0 || error <= w.error; bad |= !ok; printf("%2d rows  %-14s %d steps, %d waits a layer  error %.1e, largest %.1e of the rms%s\n", T, w.name, c.steps/8, c.waits/8, error, far/rms, ok ? "" : "  TOO LARGE"); } }
        for (auto & w : ways()) { if (T < w.from || T > w.to) continue; printf("%2d rows  %-14s", T, w.name); for (auto & part : parts) { auto & t = time[std::string(w.name) + "|" + part]; if (t.empty()) continue; std::sort(t.begin(), t.end()); const double m = t[t.size()/2]; if (part.empty()) printf(" %6.1f us a layer (%.1f to %.1f), %.1f ms for 52. Alone:", m, t[0], t.back(), m*.052); else printf("  %s %.1f", part.c_str(), m); } printf("\n"); } fflush(stdout); }
    return bad;
} }
