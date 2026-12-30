// One feed-forward layer on a GPU without a matrix unit, alone and split with the Neural Engine. Written and explained by t_muse_layer_m4.py.
// usage: t_muse_layer_m4 FOLDER compile|run ROWS:ROWS,...
#define main ane_main
#include "t_muse_ane.mm"
#undef main

int main(int argc, char ** argv) { @autoreleasepool {
    if (argc != 4) return 2;
    setvbuf(stdout, nullptr, _IOLBF, 0);
    const std::string dir = argv[1], what = argv[2], splits = argv[3];
    constexpr int D = 6656, F = 19968, N = 2048, TILES = N/128, KNOWN = 128;
    id<MTLDevice> d = MTLCreateSystemDefaultDevice(); NSError * e = nil;
    MTLCompileOptions * o = [MTLCompileOptions new]; o.preprocessorMacros = @{@"GGML_METAL_HAS_BF16": @"1"};
    NSString * text = [NSString stringWithContentsOfFile:@((dir + "/layer_m4.metal").c_str()) encoding:NSUTF8StringEncoding error:&e];
    id<MTLLibrary> l = text ? [d newLibraryWithSource:text options:o error:&e] : nil;
    if (!l) { printf("%s\n", e.localizedDescription.UTF8String); return 1; }
    auto pipe = [&](const char * n) {
        id<MTLFunction> f = [l newFunctionWithName:@(n)]; id<MTLComputePipelineState> p = f ? [d newComputePipelineStateWithFunction:f error:&e] : nil;
        if (!p) { printf("%s: %s\n", n, e ? e.localizedDescription.UTF8String : "no such function"); exit(1); }
        if (what == "compile") printf("%-28s threads %lu\n", n, (unsigned long) p.maxTotalThreadsPerThreadgroup);
        return p;
    };
    auto rows = pipe("kernel_mp_flat_rows_1"), sizes = pipe("kernel_mp_apart_sizes"), peaks = pipe("kernel_mp_apart_peaks"), join = pipe("kernel_mp_apart_join"), pick = pipe("kernel_mp_apart_pick"),
         inputs = pipe("kernel_mp_apart_inputs"), inputs_all = pipe("kernel_mp_apart_inputs_all"), unpack = pipe("kernel_mp_share_unpack"), add = pipe("kernel_mp_split_add"), middle = pipe("kernel_mp_share_middle"),
         half_inputs = pipe("kernel_mp_m2_inputs"), half_weights = pipe("kernel_mp_m2_weights_q4_K"), tiles = pipe("kernel_mp_m2_product_64");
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
    id<MTLBuffer> xh = buf(size_t(N)*F*2), wh = buf(size_t(F)*D*2);      // inputs and weights of the GPU's own rows, as half
    struct Side { MLMultiArray * codes; id<MTLBuffer> q, large, steps, bits, list; };
    auto side = [&](int K) { Side s; s.codes = surface({N, K}, true); s.q = both(s.codes, K); s.large = buf(size_t(N)*256); s.steps = buf(N*8); s.bits = buf(size_t(TILES)*K/8); s.list = buf(TILES*512); return s; };
    Side one = side(D), two = side(F);
    id<MTLBuffer> sg = buf(F*4), su = buf(F*4), sd = buf(D*4);
    id<MTLCommandQueue> q = [d newCommandQueue]; id<MTLSharedEvent> event = [d newSharedEvent];
    MTLSharedEventListener * listener = [[MTLSharedEventListener alloc] initWithDispatchQueue:dispatch_queue_create("ne", dispatch_queue_attr_make_with_qos_class(nil, QOS_CLASS_USER_INTERACTIVE, 0))];
    uint64_t tick = 0;

    struct At { id<MTLBuffer> b; size_t from = 0; };
    id<MTLComputeCommandEncoder> enc = nil;
    auto bind = [&](id<MTLComputePipelineState> p, const void * args, size_t bytes, std::initializer_list<At> b) { [enc setComputePipelineState:p]; [enc setBytes:args length:bytes atIndex:0]; int i = 1; for (auto & a : b) [enc setBuffer:a.b offset:a.from atIndex:i++]; };
    auto go = [&](id<MTLComputePipelineState> p, int K, int M, int most, std::initializer_list<At> b, MTLSize groups, int memory = 0) {
        const int dims[4] = {K, M, N, most}; bind(p, dims, 16, b);
        if (memory) [enc setThreadgroupMemoryLength:memory atIndex:0];
        [enc dispatchThreadgroups:groups threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    };
    // INT8 inputs for the Neural Engine, and the few large columns
    auto prepare = [&](id<MTLBuffer> x, Side & s, int K, bool all) {
        const int most = all ? 64 : 128;
        go(sizes, K, 0, most, {{x}, {size}}, MTLSizeMake(N, 1, 1));
        go(peaks, K, 0, most, {{x}, {size}, {classes}}, MTLSizeMake(K/256, TILES, 1));
        if (all) go(join, K, 0, most, {{classes}}, MTLSizeMake(K/256, 1, 1));
        go(pick, K, 0, most, {{classes}, {s.bits}, {s.list}}, MTLSizeMake(all ? 1 : TILES, 1, 1), 2048);
        go(all ? inputs_all : inputs, K, 0, most, {{x}, {s.bits}, {s.list}, {s.q}, {s.large}, {s.steps}}, MTLSizeMake(N, 1, 1));
    };
    auto scales = [&](id<MTLBuffer> w, id<MTLBuffer> s, int K, int M) { const int dims[4] = {K, M, N, 0}; bind(rows, dims, 16, {{w}, {s}}); [enc dispatchThreads:MTLSizeMake(M, 1, 1) threadsPerThreadgroup:MTLSizeMake(64, 1, 1)]; };
    auto halves = [&](id<MTLBuffer> x, int K) { const int a[6] = {K, 0, N, 0, 0, 0}; bind(half_inputs, a, 24, {{x}, {xh}}); [enc dispatchThreadgroups:MTLSizeMake(K/256, N/8, 1) threadsPerThreadgroup:MTLSizeMake(32, 8, 1)]; };
    // The rows from first to M on the GPU, with the half products of exact mode
    auto product = [&](id<MTLBuffer> w, id<MTLBuffer> to, int K, int M, int first) {
        int a[6] = {K, M - first, N, 0, 0, M};
        bind(half_weights, a, 24, {{w, size_t(first)*(K/256)*144}, {wh}}); [enc dispatchThreadgroups:MTLSizeMake(K/256, a[1]/8, 1) threadsPerThreadgroup:MTLSizeMake(16, 1, 1)];
        for (int stripe = 0; stripe < N/64; stripe += 4) { a[4] = stripe; bind(tiles, a, 24, {{wh}, {xh}, {to, size_t(first)*4}, {to}, {to}}); [enc dispatchThreadgroups:MTLSizeMake(4, a[1]/32, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)]; }
    };
    auto finish = [&](id<MTLBuffer> w, id<MTLBuffer> s, Side & i, id<MTLBuffer> sums, id<MTLBuffer> to, int K, int M, int m, bool all) {
        const int dims[4] = {K, m, N, all ? 64 : 128}, more[2] = {M, !all}; bind(add, dims, 16, {{w}, {i.large}, {i.steps}, {i.list}, {s}, {sums}, {to}}); [enc setBytes:more length:8 atIndex:8];
        [enc setThreadgroupMemoryLength:32*128*2 atIndex:0]; [enc setThreadgroupMemoryLength:64*32*4 atIndex:1];
        [enc dispatchThreadgroups:MTLSizeMake(N/64, m/32, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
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
        id<MTLCommandBuffer> cb = [q commandBuffer]; enc = [cb computeCommandEncoder]; const double t = now();
        halves(x, D); product(wg, gate, D, F, 0); product(wu, up, D, F, 0); activate(); halves(mid, F); product(wd, out, F, D, 0);
        [enc endEncoding]; [cb commit]; wait(cb); return now() - t;
    };
    std::vector<double> whole; for (int i = 0; i < TURNS; ++i) { const double t = alone(); if (i > 1) whole.push_back(t); }
    printf("GPU\n"); const double before = say("layer", whole); error();

    for (size_t at = 0; at < splits.size();) { @autoreleasepool {
        const size_t comma = std::min(splits.find(',', at), splits.size()); int a = 0, b = 0;
        if (sscanf(splits.substr(at, comma - at).c_str(), "%d:%d", &a, &b) != 2 || a%64 || b%64 || a < 64 || b < 64 || a >= F || b >= D) { printf("rows must be multiples of 64\n"); return 2; }
        at = comma + 1; memset(out.contents, 0, out.length);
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
            auto close = [&](uint64_t then) { [enc endEncoding]; if (then) [cb encodeSignalEvent:event value:then]; [cb commit]; return cb; };
            open(0); prepare(x, one, D, true); scales(wg, sg, D, a); scales(wu, su, D, a);
            go(unpack, D, a, 0, {{wg}, {sg}, {wb[0]}}, MTLSizeMake(a, 1, 1)); go(unpack, D, a, 0, {{wu}, {su}, {wb[1]}}, MTLSizeMake(a, 1, 1)); auto start = close(v + 1);
            open(0); halves(x, D); product(wg, gate, D, F, a); product(wu, up, D, F, a); auto first = close(0);
            open(v + 2); finish(wg, sg, one, yb[0], gate, D, F, a, true); finish(wu, su, one, yb[1], up, D, F, a, true); activate(); prepare(mid, two, F, false);
            scales(wd, sd, F, b); go(unpack, F, b, 0, {{wd}, {sd}, {wb[2]}}, MTLSizeMake(b, 1, 1)); auto join = close(v + 3);
            open(0); halves(mid, F); product(wd, out, F, D, b); auto second = close(0);
            open(v + 4); finish(wd, sd, two, yb[2], out, F, D, b, false); auto last = close(0);
            const std::vector<id<MTLCommandBuffer>> all = {start, first, join, second, last}; for (auto c : all) wait(c);
            if (state.failed) { printf("the Neural Engine failed\n"); exit(1); }
            std::vector<double> r = {now() - t, state.spent[0], state.spent[1]}; for (auto c : all) r.push_back(c.GPUEndTime - c.GPUStartTime); return r;
        };
        std::vector<std::vector<double>> times(8); for (int i = 0; i < TURNS; ++i) { auto t = turn(); if (i > 1) for (int j = 0; j < 8; ++j) times[j].push_back(t[j]); }
        const double after = say("layer", times[0]);
        const char * names[] = {"", "gate and up: Neural Engine", "down: Neural Engine", "first inputs: GPU", "gate and up: GPU", "between them: GPU", "down: GPU", "last sums: GPU"};
        for (int j : {3, 4, 1, 5, 6, 2, 7}) say(names[j], times[j]);
        printf("  %.2f times as fast, %.1f ms saved\n", before/after, (before - after)*1e3); error();
    } }
    return 0;
} }
