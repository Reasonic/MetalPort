// One feed-forward layer on the GPU alone, and split between the GPU and the Neural Engine. Written and explained by t_muse_layer.py.
// usage: t_muse_layer FOLDER compile|run ROWS:ROWS,...
#define main ane_main
#include "t_muse_ane.mm"
#undef main

// INT8 inputs and weights that come with the call, columns cut into parts of 3,328: the Neural Engine is slow with longer rows.
static Loaded share_model(const std::string & dir, int K, int M, int N) {
    const int pieces = K/3328; const Shape xs = {N, K}, ws = {M, K}, ys = {N, M}; Program p; std::string sum;
    auto part = [&](const char * n, int rows, int at, half step) {
        const std::string cut = p.op("slice_by_size", {{"x", named(n)}, {"begin", of(ints({0, at*3328}))}, {"size", of(ints({rows, 3328}))}}, I8, {rows, 3328});
        return p.op("dequantize", {{"input", named(cut)}, {"scale", of(f16(step))}, {"zero_point", of(zero8())}}, F16, {rows, 3328});
    };
    for (int i = 0; i < pieces; ++i) {
        const std::string a = part("x", N, i, 1/32.f), b = part("w", M, i, 1/1024.f);
        const std::string y = p.op("matmul", {{"x", named(a)}, {"y", named(b)}, {"transpose_x", of(yes(false))}, {"transpose_y", of(yes(true))}}, F16, ys);
        sum = i ? p.op("add", {{"x", named(sum)}, {"y", named(y)}}, F16, ys, i + 1 == pieces ? "y" : "") : y;
    }
    return load(p, p.model({{"x", xs}, {"w", ws}}, ys, true, true), dir);
}

int main(int argc, char ** argv) { @autoreleasepool {
    if (argc != 4) return 2;
    setvbuf(stdout, nullptr, _IOLBF, 0);
    const std::string dir = argv[1], what = argv[2], splits = argv[3];
    constexpr int D = 6656, F = 19968, N = 2048, TILES = N/128, KNOWN = 128;
    id<MTLDevice> d = MTLCreateSystemDefaultDevice(); NSError * e = nil;
    MTLCompileOptions * o = [MTLCompileOptions new]; o.preprocessorMacros = @{@"GGML_METAL_HAS_TENSOR": @"1", @"GGML_METAL_HAS_BF16": @"1"};
    NSString * text = [NSString stringWithContentsOfFile:@((dir + "/layer.metal").c_str()) encoding:NSUTF8StringEncoding error:&e];
    id<MTLLibrary> l = text ? [d newLibraryWithSource:text options:o error:&e] : nil;
    if (!l) { printf("%s\n", e.localizedDescription.UTF8String); return 1; }
    auto pipe = [&](const char * n) {
        id<MTLFunction> f = [l newFunctionWithName:@(n)]; id<MTLComputePipelineState> p = f ? [d newComputePipelineStateWithFunction:f error:&e] : nil;
        if (!p) { printf("%s: %s\n", n, e ? e.localizedDescription.UTF8String : "no such function"); exit(1); }
        if (what == "compile") printf("%-28s threads %lu\n", n, (unsigned long) p.maxTotalThreadsPerThreadgroup);
        return p;
    };
    auto rows = pipe("kernel_mp_flat_rows_1"), sizes = pipe("kernel_mp_apart_sizes"), peaks = pipe("kernel_mp_apart_peaks"), join = pipe("kernel_mp_apart_join"), pick = pipe("kernel_mp_apart_pick"),
         inputs = pipe("kernel_mp_apart_inputs"), inputs_all = pipe("kernel_mp_apart_inputs_all"), weights = pipe("kernel_mp_apart_weights"),
         matmul = pipe("kernel_mp_share_matmul"), matmul_all = pipe("kernel_mp_share_matmul_all"), unpack = pipe("kernel_mp_share_unpack"), add = pipe("kernel_mp_share_add"), middle = pipe("kernel_mp_share_middle");
    if (what == "compile") return 0;

    auto buf = [&](size_t n) { id<MTLBuffer> b = [d newBufferWithLength:n options:MTLResourceStorageModeShared]; memset(b.contents, 0, n); return b; };
    auto file = [&](const char * n, size_t size) { id<MTLBuffer> b = buf(size); std::ifstream f(dir + "/" + n, std::ios::binary); if (!f.read((char *) b.contents, size)) { printf("%s is too short\n", n); exit(1); } return b; };
    // Memory that both the GPU and the Neural Engine use without a copy. It stays locked, so its address does not change.
    auto both = [&](MLMultiArray * a, size_t line) {
        CVPixelBufferRef p = a.pixelBuffer; CVPixelBufferLockBaseAddress(p, 0);
        if (CVPixelBufferGetBytesPerRow(p) != line) { printf("lines of %zu bytes, not %zu\n", CVPixelBufferGetBytesPerRow(p), line); exit(1); }
        const size_t page = getpagesize(), size = (line*CVPixelBufferGetHeight(p) + page - 1)/page*page;
        id<MTLBuffer> b = [d newBufferWithBytesNoCopy:CVPixelBufferGetBaseAddress(p) length:size options:MTLResourceStorageModeShared deallocator:nil];
        if (!b) { printf("the GPU cannot use a surface\n"); exit(1); }
        return b;
    };
    const size_t GB = size_t(F)*D/256*144;
    id<MTLBuffer> x = file("x.bin", size_t(N)*D*4), wg = file("gate.bin", GB), wu = file("up.bin", GB), wd = file("down.bin", GB), exact = file("exact.bin", size_t(KNOWN)*D*8);
    id<MTLBuffer> gate = buf(size_t(N)*F*4), up = buf(size_t(N)*F*4), mid = buf(size_t(N)*F*4), out = buf(size_t(N)*D*4), size = buf(N*4), classes = buf(size_t(TILES)*F*2);
    struct Side { MLMultiArray * codes; id<MTLBuffer> q, large, steps, bits, list; };
    auto side = [&](int K) { Side s; s.codes = surface({N, K}, true); s.q = both(s.codes, K); s.large = buf(size_t(N)*256); s.steps = buf(N*8); s.bits = buf(size_t(TILES)*K/8); s.list = buf(TILES*512); return s; };
    Side one = side(D), two = side(F);
    id<MTLBuffer> sg = buf(F*4), su = buf(F*4), sd = buf(D*4), apart = buf(size_t(F)*64);
    id<MTLCommandQueue> q = [d newCommandQueue]; id<MTLSharedEvent> event = [d newSharedEvent];
    MTLSharedEventListener * listener = [[MTLSharedEventListener alloc] initWithDispatchQueue:dispatch_queue_create("ne", dispatch_queue_attr_make_with_qos_class(nil, QOS_CLASS_USER_INTERACTIVE, 0))];
    uint64_t tick = 0;

    struct At { id<MTLBuffer> b; size_t from = 0; };
    id<MTLComputeCommandEncoder> enc = nil;
    auto go = [&](id<MTLComputePipelineState> p, int K, int M, int most, std::initializer_list<At> b, MTLSize groups, int threads, int memory = 0, int stride = 0, int tiles = 0) {
        const int dims[4] = {K, M, N, most}, more[2] = {stride, tiles};
        [enc setComputePipelineState:p]; [enc setBytes:dims length:16 atIndex:0];
        int i = 1; for (auto & a : b) [enc setBuffer:a.b offset:a.from atIndex:i++];
        if (stride) [enc setBytes:more length:8 atIndex:8];
        if (memory) [enc setThreadgroupMemoryLength:memory atIndex:0];
        [enc dispatchThreadgroups:groups threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)];
    };
    auto prepare = [&](id<MTLBuffer> x, Side & s, int K, bool all) {
        const int most = all ? 64 : 128;
        go(sizes, K, 0, most, {{x}, {size}}, MTLSizeMake(N, 1, 1), 32);
        go(peaks, K, 0, most, {{x}, {size}, {classes}}, MTLSizeMake(K/256, TILES, 1), 32);
        if (all) go(join, K, 0, most, {{classes}}, MTLSizeMake(K/256, 1, 1), 32);
        go(pick, K, 0, most, {{classes}, {s.bits}, {s.list}}, MTLSizeMake(all ? 1 : TILES, 1, 1), 32, 2048);
        go(all ? inputs_all : inputs, K, 0, most, {{x}, {s.bits}, {s.list}, {s.q}, {s.large}, {s.steps}}, MTLSizeMake(N, 1, 1), 32);
    };
    // The rows from first to M on the GPU
    auto product = [&](id<MTLBuffer> w, id<MTLBuffer> scales, Side & s, id<MTLBuffer> to, int K, int M, int first, bool all) {
        const size_t from = size_t(first)*(K/256)*144; const int m = M - first; const MTLSize groups = MTLSizeMake(TILES, m/64, 1);
        if (all) {
            go(weights, K, m, 64, {{w, from}, {s.list}, {scales, size_t(first)*4}, {apart}}, MTLSizeMake(m, 1, 1), 32);
            go(matmul_all, K, m, 64, {{w, from}, {s.q}, {s.large}, {s.steps}, {apart}, {scales, size_t(first)*4}, {to, size_t(first)*4}}, groups, 128, 16384, M);
        } else {
            [enc setThreadgroupMemoryLength:64*128 atIndex:1];
            go(matmul, K, m, 128, {{w, from}, {s.q}, {s.large}, {s.steps}, {s.list}, {scales, size_t(first)*4}, {to, size_t(first)*4}}, groups, 128, 16384, M);
        }
    };
    auto finish = [&](id<MTLBuffer> w, id<MTLBuffer> scales, Side & s, id<MTLBuffer> sums, id<MTLBuffer> to, int K, int M, int m, bool all) {
        go(add, K, m, all ? 64 : 128, {{w}, {s.large}, {s.steps}, {s.list}, {scales}, {sums}, {to}}, MTLSizeMake(TILES, m/64, 1), 128, 64*128, M, !all);
    };
    auto activate = [&] { [enc setComputePipelineState:middle]; int i = 0; for (auto b : {gate, up, mid}) [enc setBuffer:b offset:0 atIndex:i++]; [enc dispatchThreads:MTLSizeMake(size_t(N)*F, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)]; };
    auto wait = [&](id<MTLCommandBuffer> cb) { [cb waitUntilCompleted]; if (cb.status != MTLCommandBufferStatusCompleted) { printf("GPU: %s\n", cb.error.localizedDescription.UTF8String); exit(1); } };
    auto error = [&] {
        double worst = 0, sum = 0; const auto * a = (const float *) out.contents; const auto * b = (const double *) exact.contents;
        for (int n = 0; n < N; ++n) { double off = 0, all = 0; for (int k = 0; k < D; ++k) { const double r = b[size_t(n%KNOWN)*D + k], v = a[size_t(n)*D + k] - r; off += v*v; all += r*r; } sum += off/all; worst = std::isfinite(off) ? std::max(worst, off/all) : INFINITY; }
        printf("  error of the layer %.2e, worst token %.2e\n", std::sqrt(sum/N), std::sqrt(worst));
    };
    auto say = [](const char * n, std::vector<double> v) { std::sort(v.begin(), v.end()); printf("  %-34s median %6.2f ms (best %.2f, worst %.2f)\n", n, v[v.size()/2]*1e3, v[0]*1e3, v.back()*1e3); return v[v.size()/2]; };
    constexpr int TURNS = 11;

    auto alone = [&] {
        id<MTLCommandBuffer> cb = [q commandBuffer]; enc = [cb computeCommandEncoder];
        const double t = now();
        prepare(x, one, D, true);
        go(rows, D, F, 0, {{wg}, {sg}}, MTLSizeMake(F/64, 1, 1), 64); product(wg, sg, one, gate, D, F, 0, true);
        go(rows, D, F, 0, {{wu}, {su}}, MTLSizeMake(F/64, 1, 1), 64); product(wu, su, one, up, D, F, 0, true);
        activate(); prepare(mid, two, F, false);
        go(rows, F, D, 0, {{wd}, {sd}}, MTLSizeMake(D/64, 1, 1), 64); product(wd, sd, two, out, F, D, 0, false);
        [enc endEncoding]; [cb commit]; wait(cb);
        return now() - t;
    };
    std::vector<double> whole; for (int i = 0; i < TURNS; ++i) { const double t = alone(); if (i > 1) whole.push_back(t); }
    printf("GPU\n"); const double before = say("layer", whole); error();

    for (size_t at = 0; at < splits.size();) { @autoreleasepool {
        const size_t comma = std::min(splits.find(',', at), splits.size()); int a = 0, b = 0;
        if (sscanf(splits.substr(at, comma - at).c_str(), "%d:%d", &a, &b) != 2 || a%64 || b%64 || a < 64 || b < 64 || a >= F || b >= D) { printf("rows must be multiples of 64\n"); return 2; }
        at = comma + 1;
        Loaded wide = share_model(dir, D, a, N), down = share_model(dir, F, b, N); if (!wide.model || !down.model) return 1;
        printf("split: %d of %d rows of gate and up, %d of %d of down\n  gate and up on%s\n  down on%s\n", a, F, b, D, wide.devices.c_str(), down.devices.c_str());
        MLMultiArray * w[3] = {surface({a, D}, true), surface({a, D}, true), surface({b, F}, true)}, * y[3] = {surface({N, a}), surface({N, a}), surface({N, b})};
        struct Call { MLModel * model; MLDictionaryFeatureProvider * in; MLPredictionOptions * to; CVPixelBufferRef result; };       // blocks cannot hold arrays
        struct Shared { Call calls[3]; double spent[2] = {}; bool failed = false; } state; Shared * const share = &state;
        id<MTLBuffer> wb[3], yb[3]; for (int i = 0; i < 3; ++i) { wb[i] = both(w[i], i < 2 ? D : F); yb[i] = both(y[i], (i < 2 ? a : b)*2); }
        for (int i = 0; i < 3; ++i) state.calls[i] = {(i < 2 ? wide : down).model, feed(@{@"x": i < 2 ? one.codes : two.codes, @"w": w[i]}), into(y[i]), y[i].pixelBuffer};
        auto predict = ^(int i) { NSError * bad = nil; id<MLFeatureProvider> r = [share->calls[i].model predictionFromFeatures:share->calls[i].in options:share->calls[i].to error:&bad]; if (!r || [r featureValueForName:@"y"].multiArrayValue.pixelBuffer != share->calls[i].result) share->failed = true; };
        auto turn = [&] {
            const uint64_t v = tick; tick += 4;
            [event notifyListener:listener atValue:v + 1 block:^(id<MTLSharedEvent> ev, uint64_t) { const double t = now(); predict(0); predict(1); share->spent[0] = now() - t; ev.signaledValue = v + 2; }];
            [event notifyListener:listener atValue:v + 3 block:^(id<MTLSharedEvent> ev, uint64_t) { const double t = now(); predict(2); share->spent[1] = now() - t; ev.signaledValue = v + 4; }];
            id<MTLCommandBuffer> cb = nil; const double t = now();
            auto open = [&](uint64_t after) { cb = [q commandBuffer]; if (after) [cb encodeWaitForEvent:event value:after]; enc = [cb computeCommandEncoder]; };
            auto close = [&](uint64_t then) { [enc endEncoding]; if (then) [cb encodeSignalEvent:event value:then]; [cb commit]; };
            open(0); prepare(x, one, D, true);
            go(rows, D, F, 0, {{wg}, {sg}}, MTLSizeMake(F/64, 1, 1), 64); go(rows, D, F, 0, {{wu}, {su}}, MTLSizeMake(F/64, 1, 1), 64);
            go(unpack, D, a, 0, {{wg}, {sg}, {wb[0]}}, MTLSizeMake(a, 1, 1), 32); go(unpack, D, a, 0, {{wu}, {su}, {wb[1]}}, MTLSizeMake(a, 1, 1), 32); close(v + 1);
            open(0); product(wg, sg, one, gate, D, F, a, true); product(wu, su, one, up, D, F, a, true); close(0); id<MTLCommandBuffer> first = cb;
            open(v + 2); finish(wg, sg, one, yb[0], gate, D, F, a, true); finish(wu, su, one, yb[1], up, D, F, a, true); activate(); prepare(mid, two, F, false);
            go(rows, F, D, 0, {{wd}, {sd}}, MTLSizeMake(D/64, 1, 1), 64); go(unpack, F, b, 0, {{wd}, {sd}, {wb[2]}}, MTLSizeMake(b, 1, 1), 32); close(v + 3); id<MTLCommandBuffer> join = cb;
            open(0); product(wd, sd, two, out, F, D, b, false); close(0); id<MTLCommandBuffer> second = cb;
            open(v + 4); finish(wd, sd, two, yb[2], out, F, D, b, false); close(0); wait(cb); wait(first); wait(join); wait(second);
            if (state.failed) { printf("the Neural Engine failed\n"); exit(1); }
            return std::vector<double>{now() - t, state.spent[0], first.GPUEndTime - first.GPUStartTime, state.spent[1], second.GPUEndTime - second.GPUStartTime, join.GPUEndTime - join.GPUStartTime};
        };
        std::vector<std::vector<double>> times(6); for (int i = 0; i < TURNS; ++i) { auto t = turn(); if (i > 1) for (int j = 0; j < 6; ++j) times[j].push_back(t[j]); }
        const double after = say("layer", times[0]);
        const char * names[] = {"", "gate and up: Neural Engine", "gate and up: GPU", "down: Neural Engine", "down: GPU", "between them: GPU"};
        for (int j = 1; j < 6; ++j) say(names[j], times[j]);
        printf("  %.2f times as fast, %.1f ms saved\n", before/after, (before - after)*1e3); error();
    } }
    return 0;
} }
