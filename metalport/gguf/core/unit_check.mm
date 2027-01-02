// See unit_check.h.
#include "unit_check.h"
#include "engine.h"
#include <cmath>

namespace core {

// Whole numbers from -most to most, always the same ones
struct Known {
    uint32_t state = 1;
    int next(int most) { state ^= state << 13; state ^= state >> 17; state ^= state << 5; return int(state >> 8)%(2*most + 1) - most; }
};
template<class T> static std::vector<T> numbers(Known & known, int count, int most) { std::vector<T> v(count); for (auto & x : v) x = T(known.next(most)); return v; }
// a [rows][inputs] times b [outputs][inputs], in whole numbers
template<class A, class B> static std::vector<float> product(const std::vector<A> & a, const std::vector<B> & b, int inputs) {
    const int rows = int(a.size())/inputs, outputs = int(b.size())/inputs;
    std::vector<float> sums(size_t(rows)*outputs);
    std::vector<int> x(a.begin(), a.end()), w(b.begin(), b.end());
    for (int r = 0; r < rows; ++r) for (int o = 0; o < outputs; ++o) { int s = 0; for (int i = 0; i < inputs; ++i) s += x[r*inputs + i]*w[o*inputs + i]; sums[size_t(r)*outputs + o] = float(s); }
    return sums;
}

std::vector<UnitSums> unit_sums(const Engine & engine, UnitLoad load, std::string & error) {
    static constexpr int TILES[][2] = {{48, 3}, {64, 4}, {80, 5}, {96, 3}, {128, 4}, {144, 3}, {160, 5}, {192, 4}, {224, 7}, {240, 5}, {256, 4}}, MANY = int(std::size(TILES)), MOST = 256;      // rows, SIMD groups
    std::vector<std::string> names = {load == UnitLoad::each ? "unit_check_hands_each" : load == UnitLoad::turned ? "unit_check_hands_turned" : "unit_check_hands", "unit_check_look"};
    for (const auto & t : TILES) names.push_back("unit_check_tile_" + std::to_string(t[0]));
    id<MTLDevice> device = engine.chip.device;
    std::vector<id<MTLComputePipelineState>> made(names.size());
    std::vector<std::string> wrong(names.size());
    auto * to = made.data(); auto * why = wrong.data(); const auto * from = names.data(); const Engine * e = &engine;
    dispatch_apply(names.size(), DISPATCH_APPLY_AUTO, ^(size_t i) { @autoreleasepool {
        const auto at = e->where.find(from[i]);
        if (at == e->where.end()) { why[i] = "no kernel " + from[i]; return; }
        NSError * no = nil;
        const int rows = 16;
        MTLFunctionConstantValues * values = [MTLFunctionConstantValues new];
        [values setConstantValue:&rows type:MTLDataTypeInt atIndex:0];
        id<MTLFunction> f = [e->libraries[at->second] newFunctionWithName:@(from[i].c_str()) constantValues:values error:&no];
        to[i] = f ? [device newComputePipelineStateWithFunction:f error:&no] : nil;
        if (!to[i]) why[i] = from[i] + ": " + (no.localizedDescription ?: @"no reason given").UTF8String;
        else if (to[i].threadExecutionWidth != 32) why[i] = from[i] + " doesn't run 32 lanes at a time";
    } });
    for (const auto & w : wrong) if (!w.empty()) { error = w; return {}; }

    // small enough that every sum is a whole number that even FP16 holds, as the attention's products may be calculated with less. The INT8 numbers have their full size, and their sums fit into FP32
    Known known;
    auto x = numbers<__fp16>(known, 16*32, 7), w = numbers<__fp16>(known, 32*32, 7), q = numbers<__fp16>(known, 16*128, 4), keys = numbers<__fp16>(known, 32*128, 4), parts = numbers<__fp16>(known, 16*32, 7),
        few = numbers<__fp16>(known, MOST*64, 4);
    auto tokens = numbers<signed char>(known, MOST*256, 127), weights = numbers<signed char>(known, 32*256, 127), apart = numbers<signed char>(known, 32*64, 7);
    const auto sums = product(x, w, 32), looks = product(q, keys, 128), wide = product(tokens, weights, 256), narrow = product(few, apart, 64);
    std::vector<__fp16> turned(32*128);
    for (int t = 0; t < 32; ++t) for (int i = 0; i < 128; ++i) turned[i*32 + t] = keys[t*128 + i];
    const auto takes = product(parts, turned, 32);
    if (load == UnitLoad::other) { w[5*32 + 7] += 1; keys[9*128 + 100] += 1; weights[3*256 + 200] ^= 1; apart[30*64 + 1] ^= 1; }

    const auto room = [&](size_t bytes, const void * from) {
        id<MTLBuffer> b = [device newBufferWithLength:bytes + 64 options:MTLResourceStorageModeShared];
        if (b && from) memcpy(b.contents, from, bytes);
        return b;
    };
    const auto all = [&](const auto & v) { return room(v.size()*sizeof(v[0]), v.data()); };
    size_t floats = 16*32 + 16*(32 + 128 + 128);
    for (const auto & t : TILES) floats += size_t(t[0])*64;
    id<MTLBuffer> out = room(floats*4, nullptr), xb = all(x), wb = all(w), qb = all(q), kb = all(keys), pb = all(parts), fb = all(few), tb = all(tokens), gb = all(weights), ab = all(apart);
    id<MTLCommandQueue> queue = [device newCommandQueue];       // its own, so it disturbs nobody's order
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (!out || !xb || !wb || !qb || !kb || !pb || !fb || !tb || !gb || !ab || !enc) { error = "no memory for the check"; return {}; }
    float * got = (float *) out.contents;
    std::fill(got, got + floats, NAN);
    const auto run = [&](size_t which, std::initializer_list<id<MTLBuffer>> in, size_t at, int groups) {
        [enc setComputePipelineState:made[which]];
        int i = 1;
        for (id<MTLBuffer> b : in) [enc setBuffer:b offset:0 atIndex:i++];
        [enc setBuffer:out offset:at*4 atIndex:i];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(size_t(groups)*32, 1, 1)];
    };
    size_t at = 0;
    run(0, {xb, wb}, at, 1); at += 16*32;
    run(1, {qb, kb, pb}, at, 1); at += 16*(32 + 128 + 128);
    for (int i = 0; i < MANY; ++i) { run(2 + i, {tb, gb, fb, ab}, at, TILES[i][1]); at += size_t(TILES[i][0])*64; }
    [enc endEncoding]; [cb commit]; [cb waitUntilCompleted];
    if (cb.status != MTLCommandBufferStatusCompleted) { error = (cb.error.localizedDescription ?: @"the check didn't end").UTF8String; return {}; }

    std::vector<UnitSums> result;
    const auto compare = [&](const std::string & name, const float * have, const std::vector<float> & want, size_t count, int step = 1) {
        UnitSums s{name, 0, int(count)};
        for (size_t i = 0; i < count; ++i) s.wrong += !(have[i*step] == want[i]);           // what is no number is wrong too
        result.push_back(s);
    };
    compare("FP16 x FP16", got, sums, sums.size()); got += 16*32;
    compare("attention's scores", got, looks, looks.size()); got += 16*32;
    compare("attention's sums in FP16", got, takes, takes.size()); got += 16*128;
    compare("attention's sums in FP32", got, takes, takes.size()); got += 16*128;
    for (const auto & t : TILES) {
        const std::string rows = " of " + std::to_string(t[0]) + " rows";
        compare("INT8 x INT8" + rows, got, wide, size_t(t[0])*32, 2); compare("FP16 x INT8" + rows, got + 1, narrow, size_t(t[0])*32, 2); got += size_t(t[0])*64;
    }
    return result;
}

std::string unit_check(const Engine & engine, UnitLoad load, int failing) { @autoreleasepool {
    std::string error, text;
    std::vector<UnitSums> sums;
    // the system can also end a command buffer because of another program's fault, so only a second failure counts. Wrong sums count at once
    for (int i = 0; i < 2 && sums.empty(); ++i) { error.clear(); if (i < failing) error = "a test lets it fail"; else sums = unit_sums(engine, load, error); }
    int wrong = 0;
    for (const auto & s : sums) if (s.wrong && ++wrong <= 3) text += (wrong > 1 ? ", " : "") + s.name + ": " + std::to_string(s.wrong) + " of " + std::to_string(s.of);
    if (!error.empty()) return "its matrix unit can't be checked: " + error;
    if (!wrong) return {};
    return "its matrix unit gives wrong sums (" + text + (wrong > 3 ? ", and " + std::to_string(wrong - 3) + " other kinds" : "") + ")";
} }

}  // namespace core
