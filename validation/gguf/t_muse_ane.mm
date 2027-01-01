// What can the Neural Engine take over from the GPU in Muse's feed-forward layers? Made-up weights, no model file, fast mode only.
// usage: t_muse_ane FOLDER tiny|check|time|rate|sync [ARM,ARM] [WIDE.metal]
//   check  loads each arm, runs it once and compares 256 results with sums made on the CPU
//   tiny   check with 512 x 256 instead of 6656 x 9984, a test of this file
//   time   the same as check, then its speed for 0.7 s. Does not use the GPU, so another program may keep the GPU busy
//   rate   the same as check, then its speed alone, the GPU's speed alone, and both at the same time
//   sync   the time from the end of a GPU command buffer to a prediction, and from its end to the next command buffer
//   files  given88 with real numbers for t_muse_share.py: each line of the input names three files, INT8 inputs of 1,024 tokens,
//          INT8 weights and the results as half, which are the sums times 2^-15. Prints the milliseconds of each run.
//          MP_PIECES cuts the columns into so many equal parts and adds their products inside the model, MP_TOKENS sets the tokens
//   pack   compiles the model of build_t_muse_share for MP_SHAPE and MP_TOKENS and saves it as MP_KEEP, in blocks of 256 rows and 3,328 columns.
//          MP_USE takes only the last rows of the weights, MP_PART sets the columns of a block
// MP_CPU=1 keeps Core ML on the CPU, to test the model descriptions without the Neural Engine.
// MP_SHAPE=K,M sets another size. MP_SHOW=1 prints the first results.
// MP_STAGE=1..5 ends ffn4 early, to find a wrong operation: 1 gate, 2 up, 3 SiLU(gate), 4 the product, 5 the product rounded to 8 bits.
// MP_INNER sets the step of that rounding, 0 leaves it out.
// FOLDER gets the temporary models and is emptied again after each arm. WIDE.metal is museWide's text; without it the GPU work
// is Apple's own matrix product (MPS) in half precision.
//
// Every arm is one product of K = 6656 by M = 9984 (half of Muse's 19968) for 1,024 tokens:
//   half4, half8    4-bit or 8-bit weights with one scale per row, half inputs
//   byte4, byte8    the same with inputs rounded to 8 bits
//   block4          4-bit weights with a scale and a minimum for every 256, which can hold Q4_K without any change
//   scaled4         4-bit weights with a scale for every 256 and no minimum
//   pieces4         one product for each 256 columns, each with one scale per row, and their sum; with the sums of the inputs
//                   times the minimums (26 more columns) this could hold Q4_K without any change
//   square4         byte4 with the tokens as 32 x 32 instead of 1 x 1024
//   rows4           byte4 with the token as the outer dimension, as llama.cpp stores it
//   given           the weights come with the call as half values, so that the model holds none
//   given8          the same with 8-bit weights and inputs rounded to 8 bits; one scale for all, so the caller would scale each
//                   row of the result; needs macOS 26
//   given88         given8, but the inputs come as whole INT8 numbers, as the GPU would write them. The other arms round
//                   inside, where the Neural Engine and nearbyint treat halves differently, which shows as an error of 1.1%
//   an h at the end leaves the inputs as half, an L makes 2,048 tokens of the 1,024: given8h, given8hL, pieces4h
//   ffn4            byte4 for the whole layer: gate, up, SiLU, product and down, for 9984 of the 19968 middle values
#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <QuartzCore/QuartzCore.h>
#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <fstream>
#include <mach/mach.h>
#include <map>
#include <string>
#include <thread>
#include <vector>
typedef __fp16 half;
typedef std::vector<int64_t> Shape;

// The model description is protobuf in the format that Apple publishes with Core ML Tools (Model.proto, MIL.proto).
struct Msg {
    std::string s;
    Msg & num(uint64_t v) { while (v > 127) { s += char(v | 128); v >>= 7; } s += char(v); return *this; }
    Msg & i(int f, uint64_t v) { return num(f << 3).num(v); }
    Msg & b(int f, const std::string & v) { num(f << 3 | 2).num(v.size()); s += v; return *this; }
    Msg & b(int f, const Msg & v) { return b(f, v.s); }
    Msg & kv(int f, const std::string & k, const Msg & v) { return b(f, Msg().b(1, k).b(2, v)); }
};
enum { BOOL_T = 1, STRING_T = 2, F16 = 10, I32 = 23, I4 = 25, I8 = 21, U4 = 35 };
static Msg type(int t, const Shape & dims) {
    Msg m; m.i(1, t).i(2, dims.size());
    for (auto d : dims) m.b(3, Msg().b(1, Msg().i(1, d)));
    return Msg().b(1, m);
}
static Msg value(int t, const Shape & dims, const Msg & tensor) { return Msg().b(2, type(t, dims)).b(3, Msg().b(1, tensor)); }
static Msg text(const std::string & v) { return value(STRING_T, {}, Msg().b(4, Msg().b(1, v))); }
static Msg yes(bool v) { return value(BOOL_T, {}, Msg().b(3, Msg().b(1, std::string(1, char(v))))); }
static Msg f16(half v) { return value(F16, {}, Msg().b(7, Msg().b(1, std::string((char *) &v, 2)))); }
static Msg zero8() { return value(I8, {}, Msg().b(7, Msg().b(1, std::string(1, 0)))); }
static Msg ints(std::vector<int> v, bool scalar = false) { Msg p; for (int x : v) p.num(x); return value(I32, scalar ? Shape{} : Shape{int64_t(v.size())}, Msg().b(2, Msg().b(1, p))); }
static Msg of(const Msg & v) { return Msg().b(1, Msg().b(2, v)); }
static Msg named(const std::string & n) { return Msg().b(1, Msg().b(1, n)); }

struct Weights { std::vector<int8_t> q; std::vector<half> scale, low; int K, M, blocks; bool four; float at(int m, int k) const { const int b = m*blocks + k/(K/blocks); return low.empty() ? q[size_t(m)*K + k]*float(scale[b]) : (q[size_t(m)*K + k] - float(low[b]))*float(scale[b]); } };

struct Program {
    std::string blob; Msg block; std::vector<std::string> types; int count = 0;
    Program() { blob.assign(64, 0); uint32_t v = 2; memcpy(&blob[4], &v, 4); }
    // One entry of the weight file: 64 bytes of header, then the data, both on 64 bytes.
    Msg store(int t, int filed, const Shape & dims, const std::string & bytes) {
        while (blob.size() % 64) blob += '\0';
        const uint64_t at = blob.size(), size = bytes.size(), data = at + 64;
        blob.resize(data); uint32_t mark = 0xDEADBEEF, kind = filed;
        memcpy(&blob[at], &mark, 4); memcpy(&blob[at + 4], &kind, 4); memcpy(&blob[at + 8], &size, 8); memcpy(&blob[at + 16], &data, 8);
        blob += bytes; uint32_t n; memcpy(&n, &blob[0], 4); ++n; memcpy(&blob[0], &n, 4);
        return Msg().b(2, type(t, dims)).b(5, Msg().b(1, std::string("@model_path/weights/weight.bin")).i(2, at));
    }
    std::string op(const std::string & kind, const std::vector<std::pair<std::string, Msg>> & in, int t, const Shape & out, std::string name = "") {
        if (name.empty()) name = "v" + std::to_string(count++);
        Msg m; m.b(1, kind);
        for (auto & a : in) m.kv(2, a.first, a.second);
        m.b(3, Msg().b(1, name).b(2, type(t, out))).kv(5, "name", text(name));
        block.b(3, m); return name;
    }
    std::string weights(const Weights & w, bool conv) {
        std::string data;
        if (w.four) { data.resize(w.q.size()/2); for (size_t i = 0; i < data.size(); ++i) data[i] = char((w.q[2*i] & 15) | w.q[2*i + 1] << 4); }
        else data.assign((const char *) w.q.data(), w.q.size());
        const bool low = !w.low.empty();
        Shape d = {w.M, w.K}, s = {w.M, w.blocks}; if (conv) for (int i = 0; i < 2; ++i) { d.push_back(1); s.push_back(1); }
        const int t = low ? U4 : w.four ? I4 : I8;
        std::vector<std::pair<std::string, Msg>> in = {{"data", of(store(t, low ? 11 : w.four ? 8 : 4, d, data))}, {"scale", of(store(F16, 1, s, std::string((const char *) w.scale.data(), w.scale.size()*2)))}};
        if (low) in.push_back({"offset", of(store(F16, 1, s, std::string((const char *) w.low.data(), w.low.size()*2)))});
        return op("constexpr_blockwise_shift_scale", in, F16, d);
    }
    std::string rounded(const std::string & x, const Shape & s, half step, std::string name = "") {
        const std::string q = op("quantize", {{"input", named(x)}, {"scale", of(f16(step))}, {"zero_point", of(zero8())}, {"output_dtype", of(text("int8"))}}, I8, s);
        return op("dequantize", {{"input", named(q)}, {"scale", of(f16(step))}, {"zero_point", of(zero8())}}, F16, s, name);
    }
    std::string conv(const std::string & x, const std::string & w, const Shape & out, std::string name = "") {
        return op("conv", {{"x", named(x)}, {"weight", named(w)}, {"strides", of(ints({1, 1}))}, {"pad_type", of(text("valid"))}, {"pad", of(ints({0, 0, 0, 0}))}, {"dilations", of(ints({1, 1}))}, {"groups", of(ints({1}, true))}}, F16, out, name);
    }
    std::string model(const std::vector<std::pair<std::string, Shape>> & in, const Shape & out, bool bytes = false, bool whole = false) {   // bytes: the weights come with the call as INT8, whole: the inputs too
        auto int8 = [&](const std::string & n) { return bytes && (n == "w" || (whole && n == "x")); };
        auto feature = [&](const std::string & n, const Shape & s) { Msg a; Msg d; for (auto v : s) d.num(v); a.b(1, d).i(2, int8(n) ? 131080 : 65552); return Msg().b(1, n).b(3, Msg().b(5, a)); };
        Msg f, d;
        for (auto & i : in) { f.b(1, Msg().b(1, i.first).b(2, type(int8(i.first) ? I8 : F16, i.second))); d.b(1, feature(i.first, i.second)); }
        d.b(10, feature("y", out));
        Msg b; b.b(2, std::string("y")); b.s += block.s;
        const std::string set = bytes ? "CoreML9" : "CoreML8";
        f.b(2, set).kv(3, set, b);
        return Msg().i(1, bytes ? 10 : 9).b(2, d).b(502, Msg().i(1, 1).kv(2, "main", f)).s;
    }
};

static double now() { return CFAbsoluteTimeGetCurrent(); }
static double footprint() { task_vm_info_data_t i; mach_msg_type_number_t n = TASK_VM_INFO_COUNT; task_info(mach_task_self(), TASK_VM_INFO, (task_info_t) &i, &n); return i.phys_footprint/1e6; }
static double wired() { vm_statistics64_data_t v; mach_msg_type_number_t n = HOST_VM_INFO64_COUNT; host_statistics64(mach_host_self(), HOST_VM_INFO64, (host_info64_t) &v, &n); return double(v.wire_count)*vm_kernel_page_size/1e6; }
static uint32_t seed = 1;
static uint32_t rnd() { seed ^= seed << 13; seed ^= seed >> 17; seed ^= seed << 5; return seed; }

static Weights make(int K, int M, bool four, bool blocks, bool low = false) {
    Weights w; w.K = K; w.M = M; w.four = four; w.blocks = blocks ? K/256 : 1;
    w.q.resize(size_t(K)*M);
    for (auto & v : w.q) v = low ? int8_t(rnd() >> 28) : four ? int8_t(int(rnd() >> 28) - 8) : int8_t(int(rnd() >> 24) - 128);
    for (int i = 0; i < M*w.blocks; ++i) { w.scale.push_back(half((four ? 1.f : 1/16.f)*(0.5f + (rnd() >> 24)/256.f)/64)); if (low) w.low.push_back(half(6 + (rnd() >> 24)/64.f)); }
    return w;
}
static MLMultiArray * surface(const Shape & s, bool bytes = false) {       // its memory is an IOSurface, which the Neural Engine and the GPU can both use
    size_t high = 1; NSMutableArray * shape = [NSMutableArray new];
    for (size_t i = 0; i < s.size(); ++i) { [shape addObject:@(s[i])]; if (i + 1 < s.size()) high *= s[i]; }
    CVPixelBufferRef p = nullptr;
    CVReturn e = CVPixelBufferCreate(nullptr, s.back(), high, bytes ? kCVPixelFormatType_OneComponent8 : kCVPixelFormatType_OneComponent16Half, (__bridge CFDictionaryRef) @{(id) kCVPixelBufferIOSurfacePropertiesKey: @{}, (id) kCVPixelBufferMetalCompatibilityKey: @YES}, &p);
    if (e) { printf("no surface of %lld x %zu: %d\n", s.back(), high, e); exit(1); }
    return [[MLMultiArray alloc] initWithPixelBuffer:p shape:shape];
}
template<typename F> static void lines(MLMultiArray * a, bool read, F f) {      // f(line, pointer to its values)
    CVPixelBufferRef p = a.pixelBuffer; CVPixelBufferLockBaseAddress(p, read ? kCVPixelBufferLock_ReadOnly : 0);
    char * base = (char *) CVPixelBufferGetBaseAddress(p); const size_t step = CVPixelBufferGetBytesPerRow(p);
    for (size_t i = 0; i < CVPixelBufferGetHeight(p); ++i) f(i, (half *)(base + i*step));
    CVPixelBufferUnlockBaseAddress(p, read ? kCVPixelBufferLock_ReadOnly : 0);
}

struct Loaded { MLModel * model = nil; std::string devices; double compile = 0, load = 0; };
static Loaded load(Program & p, const std::string & spec, const std::string & dir) {
    Loaded r; NSFileManager * fm = NSFileManager.defaultManager; NSError * e = nil;
    NSString * pack = @((dir + "/arm.mlpackage").c_str()); [fm removeItemAtPath:pack error:nil];
    const std::string inner = dir + "/arm.mlpackage/Data/com.apple.CoreML";
    [fm createDirectoryAtPath:@((inner + "/weights").c_str()) withIntermediateDirectories:YES attributes:nil error:&e];
    std::ofstream(inner + "/model.mlmodel", std::ios::binary) << spec;
    std::ofstream(inner + "/weights/weight.bin", std::ios::binary) << p.blob;
    NSDictionary * about = @{@"fileFormatVersion": @"1.0.0", @"rootModelIdentifier": @"A", @"itemInfoEntries": @{
        @"A": @{@"author": @"com.apple.CoreML", @"description": @"CoreML Model Specification", @"name": @"model.mlmodel", @"path": @"com.apple.CoreML/model.mlmodel"},
        @"B": @{@"author": @"com.apple.CoreML", @"description": @"CoreML Model Weights", @"name": @"weights", @"path": @"com.apple.CoreML/weights"}}};
    [[NSJSONSerialization dataWithJSONObject:about options:0 error:&e] writeToFile:[pack stringByAppendingString:@"/Manifest.json"] atomically:YES];
    double t = now();
    NSURL * made = [MLModel compileModelAtURL:[NSURL fileURLWithPath:pack] error:&e];
    r.compile = now() - t; [fm removeItemAtPath:pack error:nil];
    if (!made) { printf("  Core ML refuses it: %s\n", e.localizedDescription.UTF8String); return r; }
    MLModelConfiguration * c = [MLModelConfiguration new]; c.computeUnits = getenv("MP_CPU") ? MLComputeUnitsCPUOnly : MLComputeUnitsCPUAndNeuralEngine;
    t = now(); r.model = [MLModel modelWithContentsOfURL:made configuration:c error:&e]; r.load = now() - t;
    if (!r.model) printf("  does not load: %s\n", e.localizedDescription.UTF8String);
    dispatch_semaphore_t done = dispatch_semaphore_create(0); __block std::string where;
    [MLComputePlan loadContentsOfURL:made configuration:c completionHandler:^(MLComputePlan * plan, NSError *) {
        std::map<std::string, int> places;
        for (MLModelStructureProgramOperation * o in plan.modelStructure.program.functions[@"main"].block.operations) {
            MLComputePlanDeviceUsage * u = [plan computeDeviceUsageForMLProgramOperation:o];
            if (u) ++places[[o.operatorName componentsSeparatedByString:@"."].lastObject.UTF8String + std::string([(id) u.preferredComputeDevice isKindOfClass:MLNeuralEngineComputeDevice.class] ? "=NE" : "=CPU")];
        }
        for (auto & x : places) where += " " + std::to_string(x.second) + " " + x.first;
        dispatch_semaphore_signal(done); }];
    dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 30*NSEC_PER_SEC));
    r.devices = where;
    if (const char * keep = getenv("MP_KEEP")) { [fm removeItemAtPath:@(keep) error:nil]; if (![fm copyItemAtURL:made toURL:[NSURL fileURLWithPath:@(keep)] error:&e]) printf("  not saved: %s\n", e.localizedDescription.UTF8String); }
    [fm removeItemAtURL:made error:nil];
    return r;
}

struct Gpu {       // one product of 6656 x 9984 for 1,024 tokens, over and over
    id<MTLDevice> d = MTLCreateSystemDefaultDevice(); id<MTLCommandQueue> q = [d newCommandQueue];
    id<MTLComputePipelineState> inputs = nil, wide = nil; id<MTLBuffer> w, x, y, codes, steps; MPSMatrixMultiplication * mm = nil;
    int K, M, N;
    Gpu(int K, int M, int N, const char * text) : K(K), M(M), N(N) {
        auto buf = [&](size_t n) { id<MTLBuffer> b = [d newBufferWithLength:n options:MTLResourceStorageModeShared]; memset(b.contents, 17, n); return b; };
        if (text) {
            NSError * e = nil; MTLCompileOptions * o = [MTLCompileOptions new]; o.preprocessorMacros = @{@"GGML_METAL_HAS_TENSOR": @"1", @"GGML_METAL_HAS_BF16": @"1"};
            id<MTLLibrary> l = [d newLibraryWithSource:[NSString stringWithContentsOfFile:@(text) encoding:NSUTF8StringEncoding error:&e] options:o error:&e];
            if (!l) { printf("%s\n", e.localizedDescription.UTF8String); exit(1); }
            inputs = [d newComputePipelineStateWithFunction:[l newFunctionWithName:@"kernel_mp_muse_inputs_wide"] error:&e];
            wide = [d newComputePipelineStateWithFunction:[l newFunctionWithName:@"kernel_mp_muse_matmul_wide"] error:&e];
            w = buf(size_t(M)*K/256*144); x = buf(size_t(N)*K*4); y = buf(size_t(N)*M*4); codes = buf(size_t(N)*K*2); steps = buf(size_t(N)*K/256*8);
        } else {
            w = buf(size_t(M)*K*2); x = buf(size_t(N)*K*2); y = buf(size_t(N)*M*2);
            mm = [[MPSMatrixMultiplication alloc] initWithDevice:d transposeLeft:NO transposeRight:YES resultRows:N resultColumns:M interiorColumns:K alpha:1 beta:0];
        }
    }
    id<MTLCommandBuffer> run() {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        if (mm) {
            auto mat = [&](id<MTLBuffer> b, int r, int c) { return [[MPSMatrix alloc] initWithBuffer:b descriptor:[MPSMatrixDescriptor matrixDescriptorWithRows:r columns:c rowBytes:size_t(c)*2 dataType:MPSDataTypeFloat16]]; };
            [mm encodeToCommandBuffer:cb leftMatrix:mat(x, N, K) rightMatrix:mat(w, M, K) resultMatrix:mat(y, N, M)];
        } else {
            const int dims[4] = {K, M, N, 1}; id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            [enc setComputePipelineState:inputs]; [enc setBytes:dims length:16 atIndex:0]; [enc setBuffer:x offset:0 atIndex:1]; [enc setBuffer:codes offset:0 atIndex:2]; [enc setBuffer:steps offset:0 atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(N, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
            [enc setComputePipelineState:wide]; [enc setBytes:dims length:16 atIndex:0]; [enc setBuffer:w offset:0 atIndex:1]; [enc setBuffer:codes offset:0 atIndex:2]; [enc setBuffer:steps offset:0 atIndex:3]; [enc setBuffer:y offset:0 atIndex:4];
            [enc setThreadgroupMemoryLength:1024 atIndex:0]; [enc setThreadgroupMemoryLength:16384 atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(N/128, M/64, 1) threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];
        }
        [cb commit]; return cb;
    }
    // Runs for some seconds, or until told to stop, with two command buffers waiting. Returns products per second.
    double rate(double seconds, std::atomic<bool> * go = nullptr) {
        [run() waitUntilCompleted];
        std::vector<id<MTLCommandBuffer>> open = {run(), run()}; const double t = now(); int n = 0;
        for (;;) { [open[0] waitUntilCompleted]; if (open[0].error) { printf("GPU: %s\n", open[0].error.localizedDescription.UTF8String); exit(1); } ++n; const double at = now(); open.erase(open.begin());
            if (go ? !*go : at - t > seconds) { [open[0] waitUntilCompleted]; return double(K)*M*N*n/(at - t); } open.push_back(run()); }
    }
};

static MLDictionaryFeatureProvider * feed(NSDictionary * d) { NSError * e = nil; return [[MLDictionaryFeatureProvider alloc] initWithDictionary:d error:&e]; }
static MLPredictionOptions * into(MLMultiArray * y) { MLPredictionOptions * o = [MLPredictionOptions new]; o.outputBackings = @{@"y": y}; return o; }

// INT8 inputs and weights that come with the call, in blocks of 3,328 columns and 256 rows. Longer rows are slow, and with more than 512 rows
// a product takes 1.4 times as long and moves several times the bytes, probably because its halves no longer fit into the memory of the Neural Engine.
[[maybe_unused]] static Loaded share_model(const std::string & dir, int K, int M, int N, int use) {
    const int wide = getenv("MP_PART") ? atoi(getenv("MP_PART")) : 3328, across = K/wide, block = use % 256 ? use : 256; const Shape xs = {N, K}, ws = {M, K}, ys = {N, use}, part = {N, block}; Program p; std::vector<std::string> inputs; Msg all;
    auto cut = [&](const char * n, int skip, int rows, int at, half step) {
        const std::string c = p.op("slice_by_size", {{"x", named(n)}, {"begin", of(ints({skip, at*wide}))}, {"size", of(ints({rows, wide}))}}, I8, {rows, wide});
        return p.op("dequantize", {{"input", named(c)}, {"scale", of(f16(step))}, {"zero_point", of(zero8())}}, F16, {rows, wide});
    };
    for (int i = 0; i < across; ++i) inputs.push_back(cut("x", 0, N, i, 1/32.f));
    for (int row = 0; row < use; row += block) {
        std::string sum;
        for (int i = 0; i < across; ++i) {
            const bool last = block == use && i + 1 == across;
            const std::string b = cut("w", M - use + row, block, i, 1/1024.f);
            const std::string y = p.op("matmul", {{"x", named(inputs[i])}, {"y", named(b)}, {"transpose_x", of(yes(false))}, {"transpose_y", of(yes(true))}}, F16, part);
            sum = i ? p.op("add", {{"x", named(sum)}, {"y", named(y)}}, F16, part, last ? "y" : "") : y;
        }
        all.b(1, Msg().b(1, sum));
    }
    if (block < use) p.op("concat", {{"values", all}, {"axis", of(ints({1}, true))}, {"interleave", of(yes(false))}}, F16, ys, "y");
    return load(p, p.model({{"x", xs}, {"w", ws}}, ys, true, true), dir);
}

static int sync(const std::string & dir) {
    // Smaller products are planned on the CPU.
    Program p; const Shape xs = {1, 512, 1, 1024}, ys = {1, 256, 1, 1024}; Weights w = make(512, 256, false, false);
    p.conv("x", p.weights(w, true), ys, "y");
    Loaded m = load(p, p.model({{"x", xs}}, ys), dir); if (!m.model) return 1;
    printf("a product of 512 x 256 for 1,024 tokens, on:%s\n", m.devices.c_str());
    MLMultiArray * x = surface(xs), * y = surface(ys); lines(x, false, [&](size_t, half * v) { for (int i = 0; i < 1024; ++i) v[i] = 1; });
    auto in = feed(@{@"x": x}); auto out = into(y); NSError * e = nil;
    std::vector<double> alone, to, call, from; MLModel * model = m.model;
    for (int i = 0; i < 300; ++i) { const double t = now(); [model predictionFromFeatures:in options:out error:&e]; if (i >= 50) alone.push_back(now() - t); }
    if (e) { printf("%s\n", e.localizedDescription.UTF8String); return 1; }
    id<MTLDevice> d = MTLCreateSystemDefaultDevice(); id<MTLCommandQueue> q = [d newCommandQueue]; id<MTLSharedEvent> event = [d newSharedEvent];
    MTLSharedEventListener * listener = [[MTLSharedEventListener alloc] initWithDispatchQueue:dispatch_queue_create("ne", dispatch_queue_attr_make_with_qos_class(nil, QOS_CLASS_USER_INTERACTIVE, 0))];
    id<MTLBuffer> scratch = [d newBufferWithLength:1 << 24 options:MTLResourceStorageModeShared];
    auto fill = [&](id<MTLCommandBuffer> c) { id<MTLBlitCommandEncoder> b = [c blitCommandEncoder]; [b fillBuffer:scratch range:NSMakeRange(0, 1 << 24) value:1]; [b endEncoding]; };
    for (int i = 0; i < 300; ++i) {     // GPU work, prediction, GPU work; the second part is committed before the first one ends
        __block double begin = 0, end = 0; const uint64_t v = 2*i + 1;
        [event notifyListener:listener atValue:v block:^(id<MTLSharedEvent> ev, uint64_t) { NSError * bad = nil; begin = CACurrentMediaTime(); [model predictionFromFeatures:in options:out error:&bad]; end = CACurrentMediaTime(); ev.signaledValue = v + 1; }];
        id<MTLCommandBuffer> a = [q commandBuffer], b = [q commandBuffer];
        fill(a); [a encodeSignalEvent:event value:v]; [a commit];
        [b encodeWaitForEvent:event value:v + 1]; fill(b); [b commit]; [b waitUntilCompleted];
        if (i >= 50) { to.push_back(begin - a.GPUEndTime); call.push_back(end - begin); from.push_back(b.GPUStartTime - end); }
    }
    auto say = [](const char * n, std::vector<double> v) { std::sort(v.begin(), v.end()); printf("%-46s median %6.0f us, 5%% to 95%%: %.0f to %.0f\n", n, v[v.size()/2]*1e6, v[v.size()/20]*1e6, v[v.size()*19/20]*1e6); };
    say("prediction in a loop", alone); say("end of GPU work to start of the prediction", to); say("prediction between GPU work", call); say("end of the prediction to start of GPU work", from);
    return 0;
}

static int files(const std::string & dir, int K, int M) {
    const int N = getenv("MP_TOKENS") ? atoi(getenv("MP_TOKENS")) : 1024, pieces = getenv("MP_PIECES") ? atoi(getenv("MP_PIECES")) : 1, part = K/pieces;
    const Shape xs = {N, K}, ws = {M, K}, ys = {N, M}; Program p; std::string sum;
    auto wide = [&](const char * n, const Shape & s, half step) { return p.op("dequantize", {{"input", named(n)}, {"scale", of(f16(step))}, {"zero_point", of(zero8())}}, F16, s); };
    auto cut = [&](const char * n, int rows, int at) { return pieces == 1 ? std::string(n) : p.op("slice_by_size", {{"x", named(n)}, {"begin", of(ints({0, at*part}))}, {"size", of(ints({rows, part}))}}, I8, {rows, part}); };
    for (int i = 0; i < pieces; ++i) {
        const std::string a = wide(cut("x", N, i).c_str(), {N, part}, 1/32.f), b = wide(cut("w", M, i).c_str(), {M, part}, 1/1024.f);
        const std::string y = p.op("matmul", {{"x", named(a)}, {"y", named(b)}, {"transpose_x", of(yes(false))}, {"transpose_y", of(yes(true))}}, F16, ys, pieces == 1 ? "y" : "");
        sum = i ? p.op("add", {{"x", named(sum)}, {"y", named(y)}}, F16, ys, i + 1 == pieces ? "y" : "") : y;
    }
    Loaded m = load(p, p.model({{"x", xs}, {"w", ws}}, ys, true, true), dir); if (!m.model) return 1;
    printf("%d columns, %d rows, on:%s\n", K, M, m.devices.c_str());
    MLMultiArray * x = surface(xs, true), * w = surface(ws, true), * y = surface(ys); auto in = feed(@{@"x": x, @"w": w}); auto out = into(y);
    char name[3][1024];
    while (scanf("%1023s %1023s %1023s", name[0], name[1], name[2]) == 3) { @autoreleasepool {
        for (int i = 0; i < 2; ++i) { std::ifstream f(name[i], std::ios::binary); lines(i ? w : x, false, [&](size_t, half * v) { f.read((char *) v, K); }); if (!f) { printf("%s is too short\n", name[i]); return 1; } }
        NSError * e = nil; const double t = now(); id<MLFeatureProvider> r = [m.model predictionFromFeatures:in options:out error:&e];
        if (!r) { printf("does not run: %s\n", e.localizedDescription.UTF8String); return 1; }
        const double took = now() - t;
        { std::ofstream f(name[2], std::ios::binary); lines([r featureValueForName:@"y"].multiArrayValue, true, [&](size_t, half * v) { f.write((const char *) v, size_t(M)*2); }); }
        printf("%.2f ms\n", took*1e3);       // after the file is complete
    } }
    return 0;
}

int main(int argc, char ** argv) { @autoreleasepool {
    if (argc < 3) return 2;
    setvbuf(stdout, nullptr, _IOLBF, 0);
    const std::string dir = argv[1], what = argv[2]; std::string arms = argc > 3 ? argv[3] : "half4,half8,byte4,byte8,block4,scaled4,pieces4,square4,rows4,given,given8,ffn4";
    if (what == "sync") return sync(dir);
    const bool tiny = what == "tiny"; int K = tiny ? 512 : 6656, M = tiny ? 256 : 9984; const int N = 1024;
    if (const char * shape = getenv("MP_SHAPE")) sscanf(shape, "%d,%d", &K, &M);
    if (what == "files") return files(dir, K, M);
    if (what == "pack") {
        const int use = getenv("MP_USE") ? atoi(getenv("MP_USE")) : M; if (use < 1 || use > M) return 2;
        Loaded m = share_model(dir, K, M, getenv("MP_TOKENS") ? atoi(getenv("MP_TOKENS")) : 2048, use); if (!m.model) return 1;
        printf("%d columns, %d of %d rows, on:%s\n", K, use, M, m.devices.c_str());
        if (const char * runs = getenv("MP_RUNS")) {        // how long one product takes, with made-up bytes
            const int N = getenv("MP_TOKENS") ? atoi(getenv("MP_TOKENS")) : 2048;
            MLMultiArray * x = surface({N, K}, true), * w = surface({M, K}, true), * y = surface({N, use}); auto in = feed(@{@"x": x, @"w": w}); auto out = into(y);
            for (MLMultiArray * v : {x, w}) lines(v, false, [&](size_t l, half * to) { for (int i = 0; i < K; ++i) ((int8_t *) to)[i] = int8_t((l*31 + i*17)%255 - 127); });
            std::vector<double> times;
            for (int i = 0; i < atoi(runs); ++i) @autoreleasepool { NSError * e = nil; const double t = now(); if (![m.model predictionFromFeatures:in options:out error:&e]) return 1; times.push_back(now() - t); }
            std::sort(times.begin(), times.end());
            printf("  %d tokens: median %.2f ms, best %.2f, %.2f T products/s\n", N, times[times.size()/2]*1e3, times[0]*1e3, double(K)*use*N/times[times.size()/2]/1e12);
        }
        return 0;
    }
    const int stage = getenv("MP_STAGE") ? atoi(getenv("MP_STAGE")) : 0; const half step = 1/32.f; int bad = 0;
    Gpu * gpu = what == "rate" ? new Gpu(K, M, N, argc > 4 ? argv[4] : nullptr) : nullptr;
    if (gpu) printf("GPU alone, %s: %.2f T products/s\n", gpu->mm ? "Apple's matrix product in half" : "museWide", gpu->rate(1)/1e12);
    for (size_t at = 0; at < arms.size();) { @autoreleasepool {
        const size_t comma = std::min(arms.find(',', at), arms.size()); const std::string name = arms.substr(at, comma - at); at = comma + 1;
        std::string arm = name; const bool twice = arm.back() == 'L'; if (twice) arm.pop_back(); const bool exact = arm.back() == 'h'; if (exact) arm.pop_back();
        const int N = twice ? 2048 : 1024;
        if (@available(macOS 26, *)) {} else if (arm.substr(0, 6) == "given8") { printf("%s: needs macOS 26\n", name.c_str()); continue; }
        seed = 1; const bool rows = arm == "rows4" || arm.substr(0, 5) == "given", ffn = arm == "ffn4", given = arm.substr(0, 5) == "given", whole = arm == "given88", bytes = arm == "given8" || whole, rounds = !exact && !whole && arm != "half4" && arm != "half8" && arm != "block4" && arm != "scaled4" && arm != "given";
        const Shape grid = arm == "square4" ? Shape{32, 32} : Shape{1, N};
        const Shape xs = rows ? Shape{N, K} : Shape{1, K, grid[0], grid[1]}, mid = rows ? Shape{N, M} : Shape{1, M, grid[0], grid[1]}, ys = ffn && !stage ? xs : mid;
        const double wired0 = wired(), foot0 = footprint();
        std::vector<Weights> w; w.push_back(make(K, M, arm.back() != '8', arm == "block4" || arm == "scaled4" || arm == "pieces4", arm == "block4")); if (ffn) { w.push_back(make(K, M, true, false)); w.push_back(make(M, K, true, false)); }
        MLMultiArray * x = surface(xs, whole), * y = surface(ys), * wx = given ? surface({M, K}, bytes) : nil;
        if (bytes) std::fill(w[0].scale.begin(), w[0].scale.end(), half(1/1024.f));
        std::vector<half> xv(size_t(K)*N);      // token by token
        for (auto & v : xv) v = half((int(rnd() >> 24) + int(rnd() >> 24) + int(rnd() >> 24) - 382)/128.f);
        if (whole) for (auto & v : xv) v = half(std::nearbyint(v/step)*step);
        const int wide = int(xs.back());
        if (whole) lines(x, false, [&](size_t l, half * v) { for (int i = 0; i < K; ++i) ((int8_t *) v)[i] = int8_t(xv[l*K + i]/step); });
        else lines(x, false, [&](size_t l, half * v) { for (int i = 0; i < wide; ++i) v[i] = rows ? xv[l*K + i] : xv[size_t((l%grid[0])*grid[1] + i)*K + l/grid[0]]; });
        if (given) lines(wx, false, [&](size_t l, half * v) { if (bytes) memcpy(v, &w[0].q[l*K], K); else for (int i = 0; i < K; ++i) v[i] = half(w[0].at(int(l), i)); });
        Program p; std::vector<std::pair<std::string, Shape>> in = {{"x", xs}};
        std::string from = "x"; if (whole) from = p.op("dequantize", {{"input", named("x")}, {"scale", of(f16(step))}, {"zero_point", of(zero8())}}, F16, xs);
        if (rounds) from = p.rounded("x", xs, step);
        const half inner = getenv("MP_INNER") ? atof(getenv("MP_INNER")) : 2;        // the products of the made-up layer have an rms of about 25
        if (given) { in.push_back({"w", {M, K}});
            const std::string wide = bytes ? p.op("dequantize", {{"input", named("w")}, {"scale", of(f16(1/1024.f))}, {"zero_point", of(zero8())}}, F16, {M, K}) : "w";
            p.op("matmul", {{"x", named(from)}, {"y", named(wide)}, {"transpose_x", of(yes(false))}, {"transpose_y", of(yes(true))}}, F16, ys, "y"); }
        else if (rows) p.op("linear", {{"x", named(from)}, {"weight", named(p.weights(w[0], false))}, {"bias", of(p.store(F16, 1, {M}, std::string(size_t(M)*2, 0)))}}, F16, ys, "y");
        else if (ffn) {
            auto last = [&](int at) { return std::string(stage == at ? "y" : ""); };
            std::string g, u, m;
            if (stage != 2) g = p.conv(from, p.weights(w[0], true), mid, last(1));
            if (stage != 1 && stage != 3) u = p.conv(from, p.weights(w[1], true), mid, last(2));
            if (!stage || stage > 2) m = p.op("silu", {{"x", named(g)}}, F16, mid, last(3));
            if (!stage || stage > 3) m = p.op("mul", {{"x", named(m)}, {"y", named(u)}}, F16, mid, last(4));
            if ((!stage && inner > 0) || stage == 5) m = p.rounded(m, mid, inner, last(5));
            if (!stage) p.conv(m, p.weights(w[2], true), ys, "y");
        } else if (arm == "pieces4") {
            std::string sum; const Shape part = {1, 256, grid[0], grid[1]};
            for (int b = 0; b < K/256; ++b) {
                Weights one; one.K = 256; one.M = M; one.blocks = 1; one.four = true;
                for (int j = 0; j < M; ++j) { auto q = w[0].q.begin() + size_t(j)*K + b*256; one.q.insert(one.q.end(), q, q + 256); one.scale.push_back(w[0].scale[j*(K/256) + b]); }
                auto cut = p.op("slice_by_size", {{"x", named(from)}, {"begin", of(ints({0, b*256, 0, 0}))}, {"size", of(ints({1, 256, int(grid[0]), int(grid[1])}))}}, F16, part);
                auto y = p.conv(cut, p.weights(one, true), ys);
                sum = b ? p.op("add", {{"x", named(sum)}, {"y", named(y)}}, F16, ys, b == K/256 - 1 ? "y" : "") : y;
            }
        } else p.conv(from, p.weights(w[0], true), ys, "y");
        printf("%s: %.0f MB of weights in the file\n", name.c_str(), p.blob.size()/1e6);
        const double wired1 = wired(), foot1 = footprint();
        Loaded m = load(p, p.model(in, ys, bytes, whole), dir); std::string().swap(p.blob);
        if (!m.model) { ++bad; continue; }
        printf("  Core ML plans:%s; compile %.1f s, load %.1f s\n", m.devices.c_str(), m.compile, m.load);
        auto f = feed(given ? @{@"x": x, @"w": wx} : @{@"x": x}); auto o = into(y); NSError * e = nil;
        double t = now(); id<MLFeatureProvider> r = [m.model predictionFromFeatures:f options:o error:&e];
        if (!r) { printf("  does not run: %s\n", e.localizedDescription.UTF8String); ++bad; continue; }
        const bool same = [r featureValueForName:@"y"].multiArrayValue.pixelBuffer == y.pixelBuffer;
        printf("  first run %.1f ms; the result is %s; wired memory of the Mac %+.0f MB, this process %+.0f MB (before the model %+.0f, %+.0f)\n", (now() - t)*1e3, same ? "in our own surface" : "in ANOTHER array", wired() - wired1, footprint() - foot1, wired1 - wired0, foot1 - foot0);
        // 16 tokens x 16 results
        double off = 0, all = 0; int left = 12; std::map<std::pair<int, int>, float> got; const int out = ffn && !stage ? K : M;
        lines([r featureValueForName:@"y"].multiArrayValue, true, [&](size_t l, half * v) { for (int a = 0; a < 16; ++a) for (int b = 0; b < 16; ++b) { const int n = a*61 + 1, c = b*(out/16) + 5;
            if (rows ? int(l) == n : l == size_t(c)*grid[0] + n/grid[1]) got[{n, c}] = rows ? v[c] : v[n%grid[1]]; } });
        std::map<int, std::vector<float>> middle;
        auto round = [&](float v, float s) { return rounds ? std::max(-128.f, std::min(127.f, std::nearbyint(v/s)))*s : v; };
        for (auto & g : got) { const int n = g.first.first, c = g.first.second; double sum = 0;
            if (stage) {
                double a = 0, b = 0; for (int k = 0; k < K; ++k) { const float v = round(xv[size_t(n)*K + k], step); a += v*w[0].at(c, k); b += v*w[1].at(c, k); }
                const double s = a/(1 + std::exp(-a)); sum = stage == 1 ? a : stage == 2 ? b : stage == 3 ? s : stage == 4 ? s*b : round(float(s*b), inner);
            } else if (ffn) { auto & h = middle[n]; if (h.empty()) { h.resize(M); for (int j = 0; j < M; ++j) { double a = 0, b = 0; for (int k = 0; k < K; ++k) { const float v = round(xv[size_t(n)*K + k], step); a += v*w[0].at(j, k); b += v*w[1].at(j, k); } const float v = float(a/(1 + std::exp(-a))*b); h[j] = inner > 0 ? round(v, inner) : v; } }
                for (int k = 0; k < M; ++k) sum += double(h[k])*w[2].at(c, k); }
            else for (int k = 0; k < K; ++k) sum += double(round(xv[size_t(n)*K + k], step))*w[0].at(c, k);
            off += (sum - g.second)*(sum - g.second); all += sum*sum;
            if (getenv("MP_SHOW") && left-- > 0) printf("    token %d value %d: %.4g, CPU %.4g\n", n, c, g.second, sum); }
        printf("  %zu results, distance to the CPU's sums: %.1e rms\n", got.size(), std::sqrt(off/all));
        if (!gpu && what != "time") continue;
        const double work = double(K)*M*N*(ffn ? 3 : 1); std::vector<double> times;
        for (double end = now() + 0.7; now() < end || times.size() < 5;) { @autoreleasepool { t = now(); [m.model predictionFromFeatures:f options:o error:&e]; times.push_back(now() - t); } }
        std::sort(times.begin(), times.end()); const double alone = work/times[times.size()/2];
        printf("  alone: median %.2f ms (best %.2f, worst %.2f, %zu runs), %.2f T products/s\n", times[times.size()/2]*1e3, times[0]*1e3, times.back()*1e3, times.size(), alone/1e12);
        if (!gpu) continue;
        const double before = gpu->rate(0.4); std::atomic<bool> go{true}; double both = 0; int n = 0;
        std::thread worker([&] { both = gpu->rate(0, &go); });
        [NSThread sleepForTimeInterval:0.1]; const double t0 = now(), end = t0 + 1; double last = t0;
        while (last < end) { @autoreleasepool { [m.model predictionFromFeatures:f options:o error:&e]; ++n; last = now(); } }
        go = false; worker.join();
        printf("  together: Neural Engine %.2f T (%.0f%% of alone), GPU %.2f T (%.0f%% of %.2f), sum %.2f T = %.2f times the GPU alone\n", work*n/(last - t0)/1e12, 100*work*n/(last - t0)/alone, both/1e12, 100*both/before, before/1e12, (work*n/(last - t0) + both)/1e12, (work*n/(last - t0) + both)/before);
    } }
    return bad ? 1 : 0;
} }
