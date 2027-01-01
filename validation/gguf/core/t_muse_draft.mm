// t_muse_draft CORE_FOLDER TARGET.gguf DRAFT.gguf REF [REPEATS]: Muse's draft on our own engine, alone, against llama.cpp's values (t_core_draft_ref.cpp).
// Every recorded pass is calculated from the recorded inputs, with 8 and with 16 places: the same 16 candidates? The same guesses of a chain? For three
// passes also the values of every step. Then times of a feed and of a whole pass, and of every step alone with TRACE=1.
// Ways: the first registered one of each part, or the one named in WAYS=part=name,...
#include "../../../metalport/gguf/core/engine.h"
#include "../../../metalport/gguf/core/muse_draft.h"
#include <algorithm>
#include <cmath>
#include <cstdarg>
#include <cstdio>
#include <cstring>
#include <set>
#include <sstream>

// A small engine for the test. core's own takes its place once it runs Muse.
namespace core {
void fail(const char * format, ...) { va_list l; va_start(l, format); vprintf(format, l); va_end(l); printf("\n"); exit(1); }
std::vector<Way> & ways() { static std::vector<Way> v; return v; }
std::vector<Order> & orders() { static std::vector<Order> v; return v; }
Register::Register(Way w) { ways().push_back(std::move(w)); }
}
using namespace core;
namespace D = muse_draft;
static id<MTLDevice> device; static id<MTLCommandQueue> queue; static std::map<std::string, id<MTLLibrary>> where; static std::map<std::string, id<MTLComputePipelineState>> made;
static bool trace; static std::map<std::string, std::pair<double, int>> times; static std::vector<id<MTLResource>> reached;
static id<MTLComputePipelineState> pipeline(const std::string & f, int rows) {
    auto & p = made[f + "/" + std::to_string(rows)]; if (p) return p;
    NSError * e = nil; MTLFunctionConstantValues * v = [MTLFunctionConstantValues new]; [v setConstantValue:&rows type:MTLDataTypeInt atIndex:0]; if (!where.count(f)) fail("no kernel %s", f.c_str());
    id<MTLFunction> g = [where[f] newFunctionWithName:@(f.c_str()) constantValues:v error:&e]; p = g ? [device newComputePipelineStateWithFunction:g error:&e] : nil; if (!p) fail("%s: %s", f.c_str(), e.localizedDescription.UTF8String); return p;
}
static id<MTLComputeCommandEncoder> begin(id<MTLCommandBuffer> cb) { auto c = [cb computeCommandEncoderWithDispatchType:MTLDispatchTypeConcurrent]; for (id<MTLResource> r : reached) [c useResource:r usage:MTLResourceUsageRead | MTLResourceUsageWrite]; return c; }
static double finish(id<MTLCommandBuffer> cb) { [cb commit]; [cb waitUntilCompleted]; if (cb.error) fail("%s", cb.error.localizedDescription.UTF8String); return (cb.GPUEndTime - cb.GPUStartTime)*1e3; }
void Encoder::step(const char * name, const char * f, std::initializer_list<Span> spans, MTLSize groups, MTLSize threads, const void * bytes, size_t size) {
    auto p = pipeline(f, rows); if (p.maxTotalThreadsPerThreadgroup < threads.width*threads.height*threads.depth) fail("%s: at most %lu threads", f, p.maxTotalThreadsPerThreadgroup);
    id<MTLCommandBuffer> alone = trace ? [queue commandBuffer] : nil; auto to = trace ? begin(alone) : enc;
    [to setComputePipelineState:p]; [to setBuffer:check.buffer offset:check.at atIndex:0]; int i = 1; for (auto & s : spans) { if (s.buffer) [to setBuffer:s.buffer offset:s.at atIndex:i]; ++i; } if (size) [to setBytes:bytes length:size atIndex:30];
    [to dispatchThreadgroups:groups threadsPerThreadgroup:threads]; ++steps; open = true;
    if (trace) { [to endEncoding]; auto & t = times[name]; t.first += finish(alone); ++t.second; }
}
void Encoder::wait() { if (open && !trace) { [enc memoryBarrierWithScope:MTLBarrierScopeBuffers]; ++waits; } open = false; }
void Encoder::chat(int) {}

struct Record { int rows, columns; const float * x; };
static NSData * records_file; static std::map<std::string, Record> records; static std::vector<int> passes;
static std::string name_of(const char * n, int at, int rows) { return std::string(n) + "@" + std::to_string(at) + "/" + std::to_string(rows); }
static void load_records(const char * path) {
    NSData * d = [NSData dataWithContentsOfFile:@(path) options:NSDataReadingMappedAlways error:nil]; if (!d) fail("no %s", path);
    records_file = d; const char * p = (const char *) d.bytes, * end = p + d.length; std::set<int> at;
    while (p + 44 <= end) { int32_t h[3]; memcpy(h, p + 32, 12); const auto * x = (const float *) (p + 44); p += 44 + size_t(h[1])*size_t(h[2])*4; if (p > end) fail("%s is cut off", path); records[name_of(std::string((const char *) x - 44).c_str(), h[0], h[1])] = {h[1], h[2], x}; if (!strcmp((const char *) x - 44, "pairs")) at.insert(h[0]); }
    passes.assign(at.begin(), at.end());
}
static const Way & way(const std::string & part, int rows, const Layer & l) {
    static std::map<std::string, std::string> wanted = [] { std::map<std::string, std::string> w; std::stringstream s(getenv("WAYS") ? getenv("WAYS") : ""); std::string one; while (std::getline(s, one, ',')) { const auto i = one.find('='); if (i != one.npos) w[one.substr(0, i)] = one.substr(i + 1); } return w; }();
    Chip c; c.device = device; for (int f = 1; f < 20; ++f) if ([device supportsFamily:MTLGPUFamily(MTLGPUFamilyApple1 + f - 1)]) c.family = f; c.matrices = c.family >= 7; c.unit = c.family >= 10; c.threadgroup = int(device.maxThreadgroupMemoryLength);
    const Way * plain = nullptr;
    for (const auto & w : ways()) { if (part != w.part || rows < w.from || rows > w.to || !w.fits(c, l)) continue; if (wanted.count(part) ? wanted[part] == w.name : !std::string(w.name).ends_with(".plain")) return w; if (std::string(w.name).ends_with(".plain")) plain = &w; }
    if (!plain || (wanted.count(part) && wanted[part] != plain->name)) fail("no way for %s with %d rows", part.c_str(), rows); return *plain;
}

int main(int argc, char ** argv) { @autoreleasepool {
    if (argc < 5) fail("usage: CORE_FOLDER TARGET DRAFT REF [REPEATS]");
    const int repeats = argc > 5 ? atoi(argv[5]) : 9; device = MTLCreateSystemDefaultDevice(); queue = [device newCommandQueue]; printf("%s\n", device.name.UTF8String);
    NSString * root = @(argv[1]), * common = [NSString stringWithContentsOfFile:[root stringByAppendingPathComponent:@"core.metal"] encoding:NSUTF8StringEncoding error:nil]; if (!common) fail("no core.metal");
    NSString * folder = [root stringByAppendingPathComponent:@"muse_draft"];
    for (NSString * n in [NSFileManager.defaultManager contentsOfDirectoryAtPath:folder error:nil]) if ([n.pathExtension isEqual:@"metal"]) { NSError * e = nil; NSString * text = [NSString stringWithContentsOfFile:[folder stringByAppendingPathComponent:n] encoding:NSUTF8StringEncoding error:nil];
        id<MTLLibrary> l = [device newLibraryWithSource:[NSString stringWithFormat:@"%@\n#line 1\n%@", common, text] options:[MTLCompileOptions new] error:&e]; if (!l) fail("%s: %s", n.UTF8String, e.localizedDescription.UTF8String); for (NSString * f in l.functionNames) where[f.UTF8String] = l; }
    if (getenv("COMPILE")) { for (auto & w : ways()) for (int rows : {8, 16}) for (auto & f : w.functions) { auto p = pipeline(f, rows); if (rows == 16) printf("%-28s at most %4lu threads\n", f.c_str(), p.maxTotalThreadsPerThreadgroup); } printf("compiles\n"); return 0; }
    load_records(argv[4]);
    // weights
    std::vector<D::Layer> layers(D::LAYERS); D::Layer end; end.number = -1; size_t bytes = 0;
    File target(argv[2]), draft(argv[3]);
    auto take = [&](const File & f, const std::string & full, D::Layer & l, const std::string & name) { const auto & p = f.tensors.at(full); Tensor t; t.data = {[device newBufferWithLength:p.bytes + 256 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked], 0}; f.read(p, t.data.buffer.contents); t.type = p.type; for (int i = 0; i < 3; ++i) t.ne[i] = p.ne[i]; l.weights[name] = t; bytes += p.bytes; };
    for (const auto & [full, place] : draft.tensors) { std::string n = full; if (n.ends_with(".weight")) n.resize(n.size() - 7); int b; char rest[64]; if (sscanf(n.c_str(), "blk.%d.%63s", &b, rest) == 2) take(draft, full, layers.at(size_t(b)), rest); else take(draft, full, end, n); }
    take(target, "token_embd.weight", end, "token_embd"); take(target, "output.weight", end, "output"); for (int i = 0; i < D::LAYERS; ++i) layers[size_t(i)].number = i;
    printf("weights %.2f GB, %zu recorded passes\n", double(bytes)/1e9, passes.size());
    // places
    auto room = [&](size_t n) { return Span{[device newBufferWithLength:n options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked], 0}; }; auto F = [](Span s) { return (float *) ((char *) s.buffer.contents + s.at); };
    D::Places p; const size_t row = ROWS*size_t(D::WIDTH)*4; for (auto * s : {&p.stream, &p.added, &p.owed, &p.input, &p.sum}) *s = room(row); for (auto & s : p.taken) s = room(row);
    p.scratch = room(Places::SCRATCH); p.scores = room(size_t(ROWS)*D::TOKENS*4); p.fresh = room(D::LAYERS*2*D::SHARED*ROWS*D::HEAD*2); p.depth = room(ROWS*4); p.path = room(ROWS*4); p.tokens = room(ROWS*4); p.mix = room(2ul*ROWS*4*D::GROUPS*4); p.ids = room(ROWS*D::BEST*4); p.pairs = room(ROWS*D::BEST*D::BEST*4);
    const Record inputs = [&] { for (auto & [n, r] : records) if (n.starts_with("inputs@")) return r; fail("no inputs"); }(), tokens = [&] { for (auto & [n, r] : records) if (n.starts_with("tokens@")) return r; fail("no tokens"); }();
    const int all = inputs.rows, blocks = all/muse::BLOCK + 1; Span table = room(size_t(blocks)*8); std::vector<id<MTLBuffer>> memory; for (int b = 0; b < blocks; ++b) { memory.push_back(room(D::SHARE*D::LAYERS).buffer); ((uint64_t *) table.buffer.contents)[b] = memory.back().gpuAddress; reached.push_back(memory.back()); } p.table = table;
    for (uint32_t i = 0; i < ROWS; ++i) ((uint32_t *) p.depth.buffer.contents)[i] = ((uint32_t *) p.path.buffer.contents)[i] = i;
    for (int i = 0; i < D::PLACES; ++i) ((int *) p.tokens.buffer.contents)[i] = D::MASK;
    const Span check = room(256);
    auto set = [&](size_t at, Check c) { memcpy((char *) check.buffer.contents + at, &c, sizeof c); };
    // the feed of `rows` tokens from `from` on: Check 0 is the check they came from, Check 1 the next one
    auto feed = [&](Encoder & e, int from, int rows) {
        set(0, {uint32_t(rows), uint32_t(from), uint32_t(from), 0, 0, 1, 0, 0}); set(128, {0, uint32_t(from + rows), uint32_t(from + rows), uint32_t(rows), 0, 1, 0, 0}); e.rows = rows; e.check = check;
        way("draft.fuse", rows, end).encode(e, end, p, rows); e.wait(); for (auto & l : layers) { way("draft.keys", rows, l).encode(e, l, p, rows); e.wait(); } e.check = check + 128; way("draft.take", rows, end).encode(e, end, p, rows); e.wait();
    };
    std::function<void(const std::string &, Span)> watch;
    auto pass = [&](Encoder & e, int at, int rows) {
        if (!watch) set(128, {uint32_t(rows), uint32_t(at), uint32_t(at), 0, 0, 1, 0, 0}); e.rows = rows; e.check = check + 128; D::Places q = p; const D::Layer * before = nullptr;
        auto seen = [&](const char * n, int l, Span s) { if (watch) watch(l < 0 ? n : std::string(n) + "-" + std::to_string(l), s); };
        auto join = [&](const D::Layer & l, bool second, bool last, const char * norm) { q.second = second; q.join = last ? D::Places::LAST : before ? D::Places::MIDDLE : D::Places::FIRST; q.before = before; q.norm = l[norm].data; way("draft.join", rows, l).encode(e, l, q, rows); e.wait(); std::swap(q.stream, q.added); q.turn = 1 - q.turn; before = &l; };
        way("draft.start", rows, end).encode(e, end, q, rows); e.wait(); seen("inp_noise_embd", -1, q.stream);
        for (auto & l : layers) { join(l, false, false, "attn_norm"); if (l.number) seen("l_out", l.number - 1, q.stream); seen("attn_conv_in", l.number, q.input); way("draft.attention", rows, l).encode(e, l, q, rows); e.wait();
            join(l, true, false, "ffn_norm"); seen("ffn_conv_in", l.number, q.input); way("draft.feed", rows, l).encode(e, l, q, rows); e.wait(); seen("ffn_out", l.number, q.owed); }
        join(end, false, true, "output_norm"); seen("l_out", D::LAYERS - 1, q.stream); seen("result_norm", -1, q.input);
        way("draft.table", rows, end).encode(e, end, q, rows); e.wait(); way("draft.best", rows, end).encode(e, end, q, rows); e.wait();
    };
    auto run = [&](const std::function<void(Encoder &)> & f, int * steps = nullptr) { id<MTLCommandBuffer> cb = [queue commandBuffer]; Encoder e; e.enc = begin(cb); f(e); [e.enc endEncoding]; if (steps) *steps = e.steps; return finish(cb); };
    struct Score { int places = 0, same = 0, chains = 0, equal = 0, guesses = 0, right = 0; double off = 0; }; std::map<int, Score> score; std::vector<double> feeds;
    int fed = 0; const std::set<int> details = {passes.front(), passes[passes.size()/3], passes.back()};
    for (int at : passes) @autoreleasepool {
        for (; fed < at;) { const int rows = std::min(ROWS, at - fed); for (int k = 0; k < D::TAKEN; ++k) for (int r = 0; r < rows; ++r) memcpy(F(p.taken[k]) + size_t(r)*D::WIDTH, inputs.x + (size_t(fed + r)*D::TAKEN + size_t(k))*D::WIDTH, D::WIDTH*4); const double t = run([&](Encoder & e) { feed(e, fed, rows); }); if (rows == ROWS) feeds.push_back(t); fed += rows; }
        if (at == passes.front()) for (int l = 0; l < D::LAYERS; ++l) for (bool value : {false, true}) { const auto r = records.find(name_of(((value ? "Vcur_injected-" : "Kcur_injected-") + std::to_string(l)).c_str(), at, at)); if (r == records.end()) { printf("no reference for the stored ones of layer %d\n", l); continue; }
            double d = 0, s = 0; for (int t = 0; t < at; ++t) for (int h = 0; h < D::SHARED; ++h) for (int i = 0; i < D::HEAD; ++i) { const double want = r->second.x[(t*D::SHARED + h)*D::HEAD + i], got = ((const __fp16 *) memory[size_t(t/muse::BLOCK)].contents)[((l*2*D::SHARED + (value ? D::SHARED : 0) + h)*muse::BLOCK + t%muse::BLOCK)*D::HEAD + i]; d += (want - got)*(want - got); s += want*want; } printf("stored %s of layer %d: error %.1e\n", value ? "values" : "keys  ", l, std::sqrt(d/s)); }
        ((int *) p.tokens.buffer.contents)[0] = int(tokens.x[at]);
        for (int rows : {8, 16}) {
            const auto want = records.find(name_of("pairs", at, rows)); if (want == records.end()) fail("no pairs at %d with %d places", at, rows);
            if (details.count(at)) { set(128, {uint32_t(rows), uint32_t(at), uint32_t(at), 0, 0, 1, 0, 0}); Encoder e; id<MTLCommandBuffer> cb = [queue commandBuffer]; e.enc = begin(cb); printf("%d stored, %d places:", at, rows);
                watch = [&](const std::string & n, Span s) { [e.enc endEncoding]; finish(cb); const auto r = records.find(name_of(n.c_str(), at, rows)); if (r == records.end()) printf(" %s ?", n.c_str()); else { double worst = 0; for (int i = 0; i < rows; ++i) { double d = 0, q = 0; for (int c = 0; c < D::WIDTH; ++c) { const double w = r->second.x[size_t(i)*D::WIDTH + size_t(c)], g = F(s)[size_t(i)*D::WIDTH + size_t(c)]; d += (w - g)*(w - g); q += w*w; } worst = std::max(worst, std::isfinite(d) ? std::sqrt(d/q) : INFINITY); } printf(" %s %.1e", n.c_str(), worst); } cb = [queue commandBuffer]; e.enc = begin(cb); e.open = false; };
                pass(e, at, rows); [e.enc endEncoding]; finish(cb); watch = nullptr; printf("\n"); }
            else run([&](Encoder & e) { pass(e, at, rows); });
            auto & s = score[rows]; const float * x = want->second.x; const int * ids = (const int *) p.ids.buffer.contents; const float * pairs = F(p.pairs); int a = 0, b = 0; bool chain = true;
            for (int i = 1; i < rows; ++i) { const float * r = x + i*272; std::map<int, int> mine; for (int c = 0; c < D::BEST; ++c) mine[ids[i*D::BEST + c]] = c; int hits = 0; for (int c = 0; c < D::BEST; ++c) hits += mine.count(int(r[c])); ++s.places; s.same += hits == D::BEST;
                const float * u = r + 16 + a*16, * v = pairs + (i*16 + b)*16; a = int(std::max_element(u, u + 16) - u); b = int(std::max_element(v, v + 16) - v); if (chain) { s.off = std::max(s.off, double(std::abs(u[a] - v[b]))); chain = int(r[a]) == ids[i*16 + b]; ++s.guesses; s.right += chain; } }
            ++s.chains; s.equal += chain;
        }
    }
    for (auto & [rows, s] : score) printf("%2d places: same 16 candidates in %d of %d places, same chain in %d of %d passes, %d of %d guesses up to the first other one, largest difference of their scores %.3f\n", rows, s.same, s.places, s.equal, s.chains, s.right, s.guesses, s.off);
    std::sort(feeds.begin(), feeds.end()); if (!feeds.empty()) printf("feed of 16 rows: %.3f ms\n", feeds[feeds.size()/2]);
    const int at = passes.back(); std::map<int, std::vector<double>> t; int steps = 0; for (int i = 0; i <= repeats; ++i) for (int rows : {8, 16}) @autoreleasepool { const double ms = run([&](Encoder & e) { for (int k = 0; k < 4; ++k) pass(e, at, rows); }, &steps)/4; if (i) t[rows].push_back(ms); }
    for (auto & [rows, v] : t) { std::sort(v.begin(), v.end()); printf("pass with %2d places, %d stored: %.2f ms (%.2f to %.2f), %d steps\n", rows, at, v[v.size()/2], v[0], v.back(), steps/4); }
    if (getenv("TRACE")) for (int rows : {8, 16}) { trace = true; times.clear(); for (int i = 0; i < 6; ++i) { if (i == 1) times.clear(); run([&](Encoder & e) { pass(e, at, rows); }); } trace = false; double sum = 0; for (auto & [n, v] : times) { printf("  %-20s%3d x %7.1f us = %6.2f ms\n", n.c_str(), v.second/5, v.first/v.second*1e3, v.first/5); sum += v.first/5; } printf("  %d places, every step alone: %.2f ms\n", rows, sum); }
    printf("finished\n");
} }
