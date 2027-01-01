// test attention.metal TENSORS compile|check|time...: my way for attention with the real weights of ten layers, against FP64 on the processor, and its time. TENSORS: lines of name type shape file offset.
#define GAP_TEST 1
#import <Foundation/Foundation.h>
#include "../../../metalport/gguf/core/qwen4/attention.mm"
#include <algorithm>
#include <cmath>
#include <fcntl.h>
#include <fstream>
#include <random>
#include <unistd.h>
namespace core {
std::vector<Way> & ways() { static std::vector<Way> v; return v; }
std::vector<Order> & orders() { static std::vector<Order> v; return v; }
struct Engine { id<MTLDevice> dev; id<MTLLibrary> lib[2]; std::map<std::string, id<MTLComputePipelineState>> pipes; Check check; std::string only; bool read = false; bool wait = true;
    id<MTLComputePipelineState> pipe(const std::string & n) { auto & p = pipes[n + char('0' + check.rows) + (read ? "r" : "")]; if (!p) { NSError * e = nil; MTLFunctionConstantValues * c = [MTLFunctionConstantValues new]; const int r = check.rows; [c setConstantValue:&r type:MTLDataTypeInt atIndex:0];
        id<MTLFunction> f = [lib[read] newFunctionWithName:@(n.c_str()) constantValues:c error:&e]; p = f ? [dev newComputePipelineStateWithFunction:f error:&e] : nil; if (!p) { printf("%s: %s\n", n.c_str(), e.localizedDescription.UTF8String); exit(1); } } return p; } };
void Encoder::step(const char * name, const char * function, std::initializer_list<Span> spans, MTLSize groups, MTLSize threads, const void * bytes, size_t size) {
    if (!engine->only.empty() && (" " + engine->only + " ").find(" " + std::string(name).substr(5) + " ") == std::string::npos) return;
    const auto p = engine->pipe(function); if (p.maxTotalThreadsPerThreadgroup < threads.width) { printf("%s: %lu of %lu threads\n", function, (unsigned long) p.maxTotalThreadsPerThreadgroup, (unsigned long) threads.width); exit(1); }
    [enc setComputePipelineState:p]; [enc setBytes:&engine->check length:sizeof(Check) atIndex:0]; int i = 1; for (const Span & s : spans) [enc setBuffer:s.buffer offset:s.at atIndex:i++]; if (size) [enc setBytes:bytes length:size atIndex:30];
    [enc dispatchThreadgroups:groups threadsPerThreadgroup:threads]; ++steps; open = true; }
void Encoder::wait() { if (open) { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; ++waits; open = false; } }
}
using namespace core;
int main(int argc, char ** argv) { @autoreleasepool {
    const std::string what = argv[3]; id<MTLDevice> dev = MTLCreateSystemDefaultDevice(); NSError * err = nil; Engine E; E.dev = dev; E.check = {4, 600, 600, 0, 0, 1, {0, 0}}; printf("%s\n", dev.name.UTF8String);
    NSString * src = [@"#include <metal_stdlib>\nusing namespace metal;\nstruct Check { uint rows, stored, first, kept, turn, open, spare[2]; };\nconstant int rows [[function_constant(0)]];\n" stringByAppendingString:[NSString stringWithContentsOfFile:@(argv[1]) encoding:4 error:&err]];
    for (int r : {0, 1}) { MTLCompileOptions * o = [MTLCompileOptions new]; o.preprocessorMacros = @{@"GAP_READ": @(r), @"GAP_ALL": @1}; E.lib[r] = [dev newLibraryWithSource:src options:o error:&err]; if (!E.lib[r]) { puts(err.localizedDescription.UTF8String); return 1; } }
    std::vector<std::pair<std::string, Shape>> shapes = {{"2 1, 2 1, 4x8", {2, 1, 2, 1, 4, 8}}, {"1 1, 1 1, 2x8", {1, 1, 1, 1, 2, 8}}, {"1 2, 1 2, 2x16", {1, 2, 1, 2, 2, 16}}, {"2 2, 2 2, 4x4", {2, 2, 2, 2, 4, 4}}, {"4 1, 4 1, 8x8", {4, 1, 4, 1, 8, 8}}, {"2 1, 2 1, 4x12", {2, 1, 2, 1, 4, 12}}};
    for (int n : {1, 2, 4}) orders().push_back(order(n == 1 ? "q8.tiles1" : n == 2 ? "q8.tiles2" : "q8.tiles4", n));
    std::vector<Way> list; for (auto & s : shapes) list.push_back(attention(s.first.c_str(), s.second));
    if (what == "compile") { for (int r : {1, 2, 4, 8}) for (bool read : {false, true}) for (auto & w : list) for (auto & f : w.functions) { E.check.rows = r; E.read = read; const auto p = E.pipe(f); if (r == 4 && !read) printf("%-16s at most %lu threads, %lu bytes\n", f.c_str(), (unsigned long) p.maxTotalThreadsPerThreadgroup, (unsigned long) p.staticThreadgroupMemoryLength); } puts("compiles"); return 0; }
    // the weights
    const int L = what == "check" ? 1 : 10; const size_t ROOM = 2304; std::mt19937_64 g(7); std::normal_distribution<float> nd; auto buf = [&](size_t n) { return [dev newBufferWithLength:n options:0]; };
    std::vector<float> noise(1 << 20); for (auto & x : noise) x = nd(g);
    struct Info { std::string type, path; int64_t a, b; size_t at; }; std::map<std::string, Info> T; { std::ifstream f(argv[2]); std::string n, t, d, p; size_t o; while (f >> n >> t >> d >> p >> o) { const size_t x = d.find('x'); T[n] = {t, p, std::stoll(d), x == std::string::npos ? 1 : std::stoll(d.substr(x + 1)), o}; } }
    std::vector<Layer> layers[3]; std::vector<std::map<std::string, std::vector<uint8_t>>> file(L);      // layers by order 1, 2, 4
    for (int l = 0; l < L; ++l) { Layer y; y.number = l*4 + 3; y.attention = true; y.keep.k.buffer = buf(ROOM*1024); y.keep.v.buffer = buf(ROOM*1024); y.keep.index.buffer = buf(ROOM*256); y.keep.blocks.buffer = buf(ROOM*64);
        for (id<MTLBuffer> b : {y.keep.k.buffer, y.keep.v.buffer, y.keep.index.buffer}) { __fp16 * p = (__fp16 *) b.contents; size_t o = g(); for (size_t i = 0; i < b.length/2; ++i) p[i] = noise[(i*3 + o)%noise.size()]; }
        for (const char * n : {"attn_q", "attn_k", "attn_v", "attn_output", "attn_q_norm", "attn_k_norm", "indexer.k_proj", "indexer.k_norm"}) { const Info & i = T.at("blk." + std::to_string(y.number) + "." + n + ".weight"); Tensor t; t.type = i.type; t.ne[0] = i.a; t.ne[1] = i.b;
            std::vector<uint8_t> & b = file[l][n]; b.resize(i.type == "q8_0" ? i.a/32*34*i.b : i.a*i.b*(i.type == "f32" ? 4 : 2)); const int fd = open(i.path.c_str(), O_RDONLY); fcntl(fd, F_NOCACHE, 1); if (pread(fd, b.data(), b.size(), i.at) != ssize_t(b.size())) { puts("cannot read"); return 1; } close(fd);
            if (i.type != "q8_0") { t.data.buffer = [dev newBufferWithBytes:b.data() length:b.size() options:0]; y.weights[n] = t; } else y.weights[n] = t; }
        for (int o = 0; o < 3; ++o) { if (L > 1 && o == 0 && what == "check") continue; Layer z = y; for (auto & w : z.weights) if (w.second.type == "q8_0") { const auto & b = file[l][w.first]; w.second.data.buffer = buf(b.size()); orders()[o].make({}, w.second, b.data(), (uint8_t *) w.second.data.buffer.contents); w.second.order = orders()[o].name;
                if (!l) { std::vector<uint8_t> again(b.size()); orders()[o].back({}, w.second, (const uint8_t *) w.second.data.buffer.contents, again.data()); if (again != b) { printf("%s, %s: the way back is WRONG\n", w.first.c_str(), orders()[o].name); return 1; } } } layers[o].push_back(z); }
        if (L > 1) file[l].clear(); }
    printf("%d layers ready, the order's way back gives the file's bytes\n", L);
    Places P; P.input.buffer = buf(16*2048*4); P.owed.buffer = buf(16*2048*4); P.scratch.buffer = buf(Places::SCRATCH); for (int i = 0; i < 16*2048; ++i) ((float *) P.input.buffer.contents)[i] = noise[i];
    id<MTLCommandQueue> cq = [dev newCommandQueue]; auto which = [&](const Shape & s) { return s.N == 1 ? 0 : s.N == 2 ? 1 : 2; };
    auto run = [&](size_t w) { double us = 0; @autoreleasepool { id<MTLCommandBuffer> cb = [cq commandBuffer]; Encoder e; e.engine = &E; e.enc = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent];
        for (auto & l : layers[which(shapes[w].second)]) { list[w].encode(e, l, P, E.check.rows); e.wait(); } [e.enc endEncoding]; [cb commit]; [cb waitUntilCompleted]; if (cb.error) { puts(cb.error.localizedDescription.UTF8String); exit(1); } us = 1e6*(cb.GPUEndTime - cb.GPUStartTime)/L; } return us; };
    if (what == "check") { bool good = true;
        auto product = [&](const char * n, const float * x, int in, int out) { std::vector<double> r(out); const uint8_t * b = file[0][n].data(); double * to = r.data(); dispatch_apply(size_t(out), dispatch_get_global_queue(0, 0), ^(size_t o) { double s = 0; for (int j = 0; j < in/32; ++j) { const uint8_t * q = b + (o*(in/32) + j)*34; double t = 0; for (int i = 0; i < 32; ++i) t += double(int8_t(q[2 + i]))*x[j*32 + i]; s += t*double(*(const __fp16 *) q); } to[o] = s; }); return r; };
        auto normed = [&](double * v, int n, const char * w, int pos) { const float * f = (const float *) file[0][w].data(); double s = 0; for (int i = 0; i < n; ++i) s += v[i]*v[i]; s = 1/sqrt(s/n + 1e-6); for (int i = 0; i < n; ++i) v[i] *= s*f[i]; for (int i = 0; i < 32; ++i) { const double t = pos*pow(1e7, -i/32.0), a = v[i], b = v[i + 32]; v[i] = a*cos(t) - b*sin(t); v[i + 32] = a*sin(t) + b*cos(t); } };
        for (size_t w = 0; w < list.size(); ++w) for (int R : {1, 2, 3, 4, 8}) for (int stored : {0, 5, 601, 2040}) { E.check.rows = R; E.check.stored = E.check.first = stored; Layer & l = layers[which(shapes[w].second)][0]; double err[6] = {}, size[6] = {}; memset(P.scratch.buffer.contents, 0x7f, Places::SCRATCH); run(w);
            auto note = [&](int k, double want, double got) { const double d = want - got; err[k] += std::isfinite(d) ? d*d : INFINITY; size[k] += want*want; };
            const float * x = (const float *) P.input.buffer.contents, * owed = (const float *) P.owed.buffer.contents, * joined = (const float *) ((const char *) P.scratch.buffer.contents + 8*8192*4 + 16*16*(8*256 + 16)*4); const __fp16 * K = (const __fp16 *) l.keep.k.buffer.contents, * V = (const __fp16 *) l.keep.v.buffer.contents, * X = (const __fp16 *) l.keep.index.buffer.contents, * B = (const __fp16 *) l.keep.blocks.buffer.contents;
            for (int r = 0; r < R; ++r) { auto q = product("attn_q", x + r*2048, 2048, 8192), k = product("attn_k", x + r*2048, 2048, 512), v = product("attn_v", x + r*2048, 2048, 512); std::vector<double> mid(4096);
                for (int h = 0; h < 2; ++h) { normed(&k[h*256], 256, "attn_k_norm", stored + r); for (int i = 0; i < 256; ++i) { note(0, k[h*256 + i], K[((stored + r)*2 + h)*256 + i]); note(1, v[h*256 + i], V[((stored + r)*2 + h)*256 + i]); } }
                const uint16_t * bf = (const uint16_t *) file[0]["indexer.k_proj"].data(); for (int o = 0; o < 128; ++o) { double s = 0; for (int i = 0; i < 2048; ++i) { const uint32_t u = uint32_t(bf[o*2048 + i]) << 16; float f; memcpy(&f, &u, 4); s += double(f)*x[r*2048 + i]; } note(2, s, X[(stored + r)*128 + o]); }
                for (int h = 0; h < 16; ++h) { double * p = &q[h*512]; normed(p, 256, "attn_q_norm", stored + r); std::vector<double> s(stored + r + 1); double top = -1e300, tot = 0; for (int t = 0; t <= stored + r; ++t) { double y = 0; const __fp16 * z = K + (t*2 + h/8)*256; for (int i = 0; i < 256; ++i) y += p[i]*z[i]; s[t] = y/16; top = std::max(top, s[t]); }
                    for (int t = 0; t <= stored + r; ++t) { const double y = exp(s[t] - top); tot += y; const __fp16 * z = V + (t*2 + h/8)*256; for (int i = 0; i < 256; ++i) mid[h*256 + i] += y*z[i]; } for (int i = 0; i < 256; ++i) { mid[h*256 + i] /= tot*(1 + exp(-p[256 + i])); note(4, mid[h*256 + i], joined[r*4096 + h*256 + i]); } }
                std::vector<float> j(joined + r*4096, joined + r*4096 + 4096); auto o = product("attn_output", j.data(), 4096, 2048); for (int i = 0; i < 2048; ++i) note(5, o[i], owed[r*2048 + i]); }
            for (int b = stored/4; b*4 + 4 <= stored + R; ++b) { std::vector<double> m(128); for (int i = 0; i < 512; ++i) m[i%128] += X[b*512 + i]/4.0; normed(m.data(), 128, "indexer.k_norm", b*4); for (int i = 0; i < 128; ++i) note(3, m[i], B[b*128 + i]); }
            const double limit[6] = {1e-3, 1e-3, 1e-3, 1e-3, 2e-3, 1e-5}; bool ok = true; std::string line; const char * names[] = {"k", "v", "index", "block", "attention", "output"}; for (int i = 0; i < 6; ++i) { const double d = size[i] ? sqrt(err[i]/size[i]) : 0; ok = ok && d < limit[i]; char n[64]; snprintf(n, 64, "  %s %.1e", names[i], d); line += n; } good = good && ok;
            printf("%-16s %d rows after %4d:%s%s\n", shapes[w].first.c_str(), R, stored, line.c_str(), ok ? "" : "  WRONG"); }
        puts(good ? "all within the limits" : "WRONG"); return !good; }
    // times: each step alone, its reading alone, then all steps. Visits forwards and backwards.
    const char * steps[] = {"q", "k q v index", "attend join", "output", ""}; for (int i = 0; i < 30; ++i) run(0);
    for (int stored : {600, 2000}) for (int R : {4, 8, 2, 1}) { E.check.rows = R; E.check.stored = E.check.first = stored; printf("== %d rows after %d tokens, us a layer: way (products, output, attention): q | all products | attention + join | output | everything\n", R, stored);
        std::map<std::pair<size_t, int>, std::vector<double>> t; const int ALL = 5;
        for (int visit = 0; visit < 8; ++visit) for (size_t n = 0; n < list.size(); ++n) { const size_t w = visit%2 ? list.size() - 1 - n : n; for (int s = 0; s < ALL; ++s) for (bool read : {false, true}) { if (read && (s == 2 || s == 4 || R != 4 || stored != 600)) continue; E.only = steps[s]; E.read = read; run(w); for (int i = 0; i < 3; ++i) t[{w, s + 10*read}].push_back(run(w)); } }
        E.read = false; E.only = ""; auto mid = [&](size_t w, int s) { auto & v = t[{w, s}]; if (v.empty()) return 0.0; std::sort(v.begin(), v.end()); return v[v.size()/2]; };
        for (size_t w = 0; w < list.size(); ++w) { printf("%-16s", shapes[w].first.c_str()); for (int s = 0; s < ALL; ++s) printf(" %6.1f", mid(w, s)); if (R == 4 && stored == 600) printf("   only reading: q %.1f, all products %.1f, output %.1f", mid(w, 10), mid(w, 11), mid(w, 13)); puts(""); } fflush(stdout); }
    puts("finished");
} }
