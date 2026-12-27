// Verification projections on the matrix hardware against today's kernels. Synthetic weights, no model.
// Every output is compared with a double-precision CPU result.
// usage: probe stack.metal [rounds]
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <map>
#include <random>
#include <string>
#include <vector>

static const char * SOURCE = R"METAL(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal;
using namespace mpp::tensor_ops;
struct Args { int K, M, N; };
constant short SG [[function_constant(0)]];

struct Q5 { half d, dmin; uchar scales[12]; uchar qh[32]; uchar qs[128]; };
struct Q6 { uchar ql[128]; uchar qh[64]; char scales[16]; half d; };
struct Q8 { half d; packed_char4 q[8]; };

// One output row, inputs g*32 + j .. +3 and g*32 + 16 + j .. +3.
template<typename W> inline void four(device const Q5 * p, int g, ushort j, thread W & a, thread W & b) {
    device const Q5 & x = p[g/8]; g %= 8;
    device const uint * u = (device const uint *)x.scales;
    const ushort s = 8*(g & 3);
    const uint gain6 = g < 4 ? (u[0] >> s) & 63 : ((u[2] >> s) & 15) | (((u[0] >> s) >> 2) & 48);
    const uint bias6 = g < 4 ? (u[1] >> s) & 63 : ((u[2] >> s >> 4) & 15) | (((u[1] >> s) >> 2) & 48);
    const float gain = float(x.d)*float(gain6), bias = float(x.dmin)*float(bias6);
    device const uint * low = (device const uint *)(x.qs + 32*(g/2) + j), * high = (device const uint *)(x.qh + j);
    const ushort n = 4*(g & 1);
    a = W(gain*float4(as_type<uchar4>(((low[0] >> n) & 0x0f0f0f0fu) | (((high[0] >> g) & 0x01010101u) << 4))) - bias);
    b = W(gain*float4(as_type<uchar4>(((low[4] >> n) & 0x0f0f0f0fu) | (((high[4] >> g) & 0x01010101u) << 4))) - bias);
}
template<typename W> inline void four(device const Q6 * p, int g, ushort j, thread W & a, thread W & b) {
    device const Q6 & x = p[g/8]; g %= 8;
    const ushort seg = g & 3, half_ = g >> 2;
    device const packed_uchar4 * low = (device const packed_uchar4 *)(x.ql + 64*half_ + 32*(seg & 1) + j), * high = (device const packed_uchar4 *)(x.qh + 32*half_ + j);
    const ushort n = 4*(seg >> 1);
    const float d = x.d;
    a = W((d*float(x.scales[2*g]))*(float4(as_type<uchar4>(((as_type<uint>(uchar4(low[0])) >> n) & 0x0f0f0f0fu) | (((as_type<uint>(uchar4(high[0])) >> (2*seg)) & 0x03030303u) << 4))) - 32.f));
    b = W((d*float(x.scales[2*g + 1]))*(float4(as_type<uchar4>(((as_type<uint>(uchar4(low[4])) >> n) & 0x0f0f0f0fu) | (((as_type<uint>(uchar4(high[4])) >> (2*seg)) & 0x03030303u) << 4))) - 32.f));
}
template<typename W> inline void four(device const Q8 * p, int g, ushort j, thread W & a, thread W & b) {
    device const Q8 & x = p[g];
    const float d = x.d;
    a = W(d*float4(char4(x.q[j/4])));
    b = W(d*float4(char4(x.q[j/4 + 4])));
}

// 32 outputs, up to T tokens. SIMD groups take turns with groups of 32 inputs
// and add their subtotals at the end. Register layout as measured by t_decode_layout.
template<typename B, typename E, int T, bool FAST>
void tile(constant Args & a, device const char * w, device const float * x, device float * dst,
        threadgroup float4 * part, uint2 tg, ushort lane, ushort sg, ushort thread_) {
    matmul2d<matmul2d_descriptor(16, 32, 32, false, true, FAST, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroup> mm;
    auto l = mm.template get_left_input_cooperative_tensor<float, E, float>();
    auto r = mm.template get_right_input_cooperative_tensor<float, E, float>();
    auto c = mm.template get_destination_cooperative_tensor<decltype(l), decltype(r), float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < 16; ++i) { c[i] = 0; l[i] = 0; } // the unit takes 16 tokens; unused ones stay zero
    typedef vec<E, 4> W;
    const int r0 = tg.x*32, t0 = tg.y*T;
    // Ask the unit where each run of four slots belongs instead of assuming a lane order.
    const ushort j = r.get_multidimensional_index(ushort(0))[0], lj = l.get_multidimensional_index(ushort(0))[0];
    const ulong pitch = ulong(a.K/int(sizeof(B) == 34 ? 32 : 256));
    device const B * rows[4];
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < 4; ++i) rows[i] = (device const B *)w + ulong(min(r0 + int(r.get_multidimensional_index(ushort(4*i))[1]), a.M - 1))*pitch;
    device const float * in[2];
    in[0] = x + ulong(min(t0 + int(l.get_multidimensional_index(ushort(0))[1]), a.N - 1))*a.K + lj;
    in[1] = x + ulong(min(t0 + int(l.get_multidimensional_index(ushort(4))[1]), a.N - 1))*a.K + lj;
    for (int g = sg; g < a.K/32; g += SG) {
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < 4; ++i) {
            W p, q;
            four(rows[i], g, j, p, q);
            #pragma clang loop unroll(full)
            for (ushort v = 0; v < 4; ++v) { r[4*i + v] = p[v]; r[16 + 4*i + v] = q[v]; }
        }
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < (T > 8 ? 2 : 1); ++i) {
            const float4 p = *(device const float4 *)(in[i] + g*32), q = *(device const float4 *)(in[i] + g*32 + 16);
            #pragma clang loop unroll(full)
            for (ushort v = 0; v < 4; ++v) { l[4*i + v] = p[v]; l[8 + 4*i + v] = q[v]; }
        }
        mm.run(l, r, c);
    }
    // part[sg][token][8]
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < 4; ++i) {
        auto at = c.get_multidimensional_index(ushort(4*i));
        const ushort token = at[1];
        if (token < T) part[(sg*T + token)*8 + int(at[0])/4] = float4(c[4*i], c[4*i+1], c[4*i+2], c[4*i+3]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (ushort i = thread_; i < T*8; i += 32*SG) {
        float4 sum = part[i];
        for (ushort s = 1; s < SG; ++s) sum += part[s*T*8 + i];
        const int row = r0 + 4*(i%8), n = t0 + i/8;
        if (n < a.N) {
            #pragma clang loop unroll(full)
            for (ushort v = 0; v < 4; ++v) if (row + v < a.M) dst[ulong(n)*a.M + row + v] = sum[v];
        }
    }
}
// Full-precision unit path. Weights are the left operand, so a lane holds four rows of
// inputs c, c+1, c+8, c+9 and the same 16 further on.
inline uint two(device const ushort * p, ushort i) { return uint(p[i]) | uint(p[i + 4]) << 16; }
inline void eight(device const Q5 * p, int g, ushort c, thread float4 & a, thread float4 & b) {
    device const Q5 & x = p[g/8]; g %= 8;
    device const uint * u = (device const uint *)x.scales;
    const ushort s = 8*(g & 3);
    const uint gain6 = g < 4 ? (u[0] >> s) & 63 : ((u[2] >> s) & 15) | (((u[0] >> s) >> 2) & 48);
    const uint bias6 = g < 4 ? (u[1] >> s) & 63 : ((u[2] >> s >> 4) & 15) | (((u[1] >> s) >> 2) & 48);
    const float gain = float(x.d)*float(gain6), bias = float(x.dmin)*float(bias6);
    device const ushort * low = (device const ushort *)(x.qs + 32*(g/2) + c), * high = (device const ushort *)(x.qh + c);
    const ushort n = 4*(g & 1);
    a = gain*float4(as_type<uchar4>(((two(low, 0) >> n) & 0x0f0f0f0fu) | (((two(high, 0) >> g) & 0x01010101u) << 4))) - bias;
    b = gain*float4(as_type<uchar4>(((two(low, 8) >> n) & 0x0f0f0f0fu) | (((two(high, 8) >> g) & 0x01010101u) << 4))) - bias;
}
inline void eight(device const Q6 * p, int g, ushort c, thread float4 & a, thread float4 & b) {
    device const Q6 & x = p[g/8]; g %= 8;
    const ushort seg = g & 3, upper = g >> 2, n = 4*(seg >> 1);
    device const ushort * low = (device const ushort *)(x.ql + 64*upper + 32*(seg & 1) + c), * high = (device const ushort *)(x.qh + 32*upper + c);
    const float d = x.d;
    a = (d*float(x.scales[2*g]))*(float4(as_type<uchar4>(((two(low, 0) >> n) & 0x0f0f0f0fu) | (((two(high, 0) >> (2*seg)) & 0x03030303u) << 4))) - 32.f);
    b = (d*float(x.scales[2*g + 1]))*(float4(as_type<uchar4>(((two(low, 8) >> n) & 0x0f0f0f0fu) | (((two(high, 8) >> (2*seg)) & 0x03030303u) << 4))) - 32.f);
}
inline void eight(device const Q8 * p, int g, ushort c, thread float4 & a, thread float4 & b) {
    device const ushort * q = (device const ushort *)((device const uchar *)p[g].q + c);
    const float d = p[g].d;
    a = d*float4(as_type<char4>(two(q, 0)));
    b = d*float4(as_type<char4>(two(q, 8)));
}
template<typename B, typename E, int ROWS>
void flip(constant Args & a, device const char * w, device const float * x, device float * dst,
        threadgroup float * part, uint2 tg, ushort lane, ushort sg, ushort thread_) {
    matmul2d<matmul2d_descriptor(ROWS, 16, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroup> mm;
    auto l = mm.template get_left_input_cooperative_tensor<E, float, float>();
    auto r = mm.template get_right_input_cooperative_tensor<E, float, float>();
    auto c = mm.template get_destination_cooperative_tensor<decltype(l), decltype(r), float>();
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < ROWS/2; ++i) c[i] = 0;
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < 16; ++i) r[i] = 0;
    const int r0 = tg.x*ROWS, T = a.N;
    const ulong pitch = ulong(a.K/int(sizeof(B) == 34 ? 32 : 256));
    const ushort col = l.get_multidimensional_index(ushort(0))[0];
    device const B * rows[ROWS/8];
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < ROWS/8; ++i) rows[i] = (device const B *)w + ulong(min(r0 + int(l.get_multidimensional_index(ushort(8*i))[1]), a.M - 1))*pitch;
    device const float * in[4]; bool live[4];
    const ushort rc = r.get_multidimensional_index(ushort(0))[0];
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < 4; ++i) {
        const int n = r.get_multidimensional_index(i)[1];
        live[i] = n < T;
        in[i] = x + ulong(live[i] ? n : 0)*a.K + rc;
    }
    for (int g = sg; g < a.K/32; g += SG) {
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < ROWS/8; ++i) {
            float4 p, q;
            eight(rows[i], g, col, p, q);
            #pragma clang loop unroll(full)
            for (ushort v = 0; v < 4; ++v) { l[8*i + v] = E(p[v]); l[8*i + 4 + v] = E(q[v]); }
        }
        #pragma clang loop unroll(full)
        for (ushort i = 0; i < 4; ++i) if (live[i]) {
            #pragma clang loop unroll(full)
            for (ushort v = 0; v < 4; ++v) r[4*v + i] = in[i][32*g + 8*v];
        }
        mm.run(l, r, c);
    }
    #pragma clang loop unroll(full)
    for (ushort i = 0; i < ROWS/2; ++i) {
        auto at = c.get_multidimensional_index(i);
        if (int(at[0]) < T) part[(sg*T + int(at[0]))*ROWS + int(at[1])] = c[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float4 * four_ = (threadgroup float4 *)part;
    for (ushort i = thread_; i < T*ROWS/4; i += 32*SG) {
        float4 sum = four_[i];
        for (ushort s = 1; s < SG; ++s) sum += four_[s*T*ROWS/4 + i];
        const int row = r0 + 4*(i%(ROWS/4)), n = i/(ROWS/4);
        #pragma clang loop unroll(full)
        for (ushort v = 0; v < 4; ++v) if (row + v < a.M) dst[ulong(n)*a.M + row + v] = sum[v];
    }
}
#define FLIP(name, B, E, R) kernel void name(constant Args & a [[buffer(0)]], device const char * w [[buffer(1)]], \
    device const float * x [[buffer(2)]], device float * dst [[buffer(3)]], threadgroup float * part [[threadgroup(0)]], \
    uint2 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], \
    ushort sg [[simdgroup_index_in_threadgroup]], ushort th [[thread_index_in_threadgroup]]) \
    { flip<B, E, R>(a, w, x, dst, part, tg, lane, sg, th); }
#define FLIPS(q, B) FLIP(q##_fp32_32, B, float, 32) FLIP(q##_fp32_16, B, float, 16) FLIP(q##_fp16_32, B, half, 32)
FLIPS(q5, Q5) FLIPS(q6, Q6) FLIPS(q8, Q8)
#define TILE(name, B, E, T, F) kernel void name(constant Args & a [[buffer(0)]], device const char * w [[buffer(1)]], \
    device const float * x [[buffer(2)]], device float * dst [[buffer(3)]], threadgroup float4 * part [[threadgroup(0)]], \
    uint2 tg [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]], \
    ushort sg [[simdgroup_index_in_threadgroup]], ushort th [[thread_index_in_threadgroup]]) \
    { tile<B, E, T, F>(a, w, x, dst, part, tg, lane, sg, th); }
#define ALL(q, B) TILE(q##_half_4, B, half, 4, true) TILE(q##_half_8, B, half, 8, true) TILE(q##_half_16, B, half, 16, true) \
    TILE(q##_float_4, B, float, 4, true) TILE(q##_float_8, B, float, 8, true) \
    TILE(q##_strict_4, B, half, 4, false) TILE(q##_strict_8, B, half, 8, false)
ALL(q5, Q5) ALL(q6, Q6) ALL(q8, Q8)
)METAL";

struct Args { int K, M, N; };
struct Old { int32_t ne00, ne01, ne02; uint64_t nb00, nb01, nb02, nb03; int32_t ne10, ne11, ne12; uint64_t nb10, nb11, nb12, nb13;
    int32_t ne0, ne1, nr0; int16_t r2, r3; int32_t mp_draft_rows; };
static float h2f(const uint8_t * p) { __fp16 v; memcpy(&v, p, 2); return v; }

// Block layouts as documented by ggml. Weights of one row in double precision.
static void cpu_row(int q, const uint8_t * p, int K, double * out) {
    if (q == 8) for (int k = 0; k < K; ++k) out[k] = double(h2f(p + k/32*34))*(int8_t)p[k/32*34 + 2 + k%32];
    if (q == 6) for (int k = 0; k < K; ++k) {
        const uint8_t * b = p + k/256*210; const int i = k%256, h = i/128, s = i%128/32, j = i%32;
        const int lo = (b[64*h + 32*(s & 1) + j] >> (4*(s >> 1))) & 15, hi = (b[128 + 32*h + j] >> (2*s)) & 3;
        out[k] = double(h2f(b + 208))*(int8_t)b[192 + i/16]*((lo | hi << 4) - 32);
    }
    if (q == 5) for (int k = 0; k < K; ++k) {
        const uint8_t * b = p + k/256*176; const int g = k%256/32, j = k%32;
        const uint8_t * s = b + 4;
        const int sc = g < 4 ? s[g] & 63 : (s[8 + g - 4] & 15) | ((s[g - 4] >> 6) << 4);
        const int mn = g < 4 ? s[4 + g] & 63 : (s[8 + g - 4] >> 4) | ((s[4 + g - 4] >> 6) << 4);
        const int code = ((b[48 + 32*(g/2) + j] >> (4*(g & 1))) & 15) | (((b[16 + j] >> g) & 1) << 4);
        out[k] = double(h2f(b))*sc*code - double(h2f(b + 2))*mn;
    }
}

int main(int argc, char ** argv) { @autoreleasepool {
    const int rounds = argc > 2 ? atoi(argv[2]) : 11;
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [dev newCommandQueue];
    NSError * error = nil;
    MTLCompileOptions * options = [MTLCompileOptions new];
    options.languageVersion = (MTLLanguageVersion)((4 << 16) + 0);
    id<MTLLibrary> lib = [dev newLibraryWithSource:@(SOURCE) options:options error:&error];
    if (!lib) { fprintf(stderr, "new: %s\n", error.localizedDescription.UTF8String); return 1; }
    options.preprocessorMacros = @{@"GGML_METAL_HAS_BF16": @"1", @"GGML_METAL_HAS_TENSOR": @"1"};
    NSString * text = [NSString stringWithContentsOfFile:@(argv[1]) encoding:NSUTF8StringEncoding error:&error];
    id<MTLLibrary> stack = [dev newLibraryWithSource:text options:options error:&error];
    if (!stack) { fprintf(stderr, "today: %s\n", error.localizedDescription.UTF8String); return 1; }
    std::map<std::string, id<MTLComputePipelineState>> cache;
    auto pipe = [&](const std::string & name, int nsg, bool old) {
        auto & p = cache[name + std::to_string(nsg)];
        if (p) return p;
        MTLFunctionConstantValues * v = [MTLFunctionConstantValues new];
        const short s = nsg, one = 1; const bool no = false;
        if (old) {
            for (int i : std::vector<int>{0}) [v setConstantValue:&s type:MTLDataTypeShort atIndex:600 + i];
            for (int i : std::vector<int>{2, 3, 4}) [v setConstantValue:&one type:MTLDataTypeShort atIndex:600 + i];
            [v setConstantValue:&no type:MTLDataTypeBool atIndex:600 + 5];
        } else [v setConstantValue:&s type:MTLDataTypeShort atIndex:0];
        id<MTLFunction> f = [(old ? stack : lib) newFunctionWithName:@(name.c_str()) constantValues:v error:&error];
        if (f) p = [dev newComputePipelineStateWithFunction:f error:&error];
        if (!p) { fprintf(stderr, "%s: %s\n", name.c_str(), error.localizedDescription.UTF8String); exit(1); }
        return p;
    };
    std::mt19937 rng(11);
    std::normal_distribution<float> normal;
    struct Shape { int q, K, M; };
    const Shape shapes[] = {{5, 2048, 12288}, {8, 4096, 2048}, {8, 8192, 260}, {8, 2048, 512}, {8, 2048, 8192}, {8, 512, 2048}, {6, 256, 8192}, {6, 2048, 248320}};
    struct Kernel { std::string name; int nsg, nr0, nr1; bool old; };
    for (auto & s : shapes) for (int N : {4, 8}) {
        if (argc > 3 && atoi(argv[3]) && s.q != atoi(argv[3])) continue;
        const size_t line = size_t(s.K)/(s.q == 8 ? 32 : 256)*(s.q == 8 ? 34 : s.q == 6 ? 210 : 176), size = line*s.M;
        const int copies = std::max<size_t>(1, std::min<size_t>(60, (size_t(400) << 20)/size));
        const size_t stride = (size + 16383) & ~size_t(16383), out = (size_t(s.M)*N*4 + 16383) & ~size_t(16383);
        id<MTLBuffer> w = [dev newBufferWithLength:stride*copies options:MTLResourceStorageModeShared];
        id<MTLBuffer> x = [dev newBufferWithLength:size_t(s.K)*N*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> d = [dev newBufferWithLength:out*copies options:MTLResourceStorageModeShared];
        uint8_t * b = (uint8_t *)w.contents;
        for (size_t i = 0; i + 4 <= size; i += 4) { uint32_t v = rng(); memcpy(b + i, &v, 4); }
        for (size_t i = size & ~size_t(3); i < size; ++i) b[i] = rng();
        const size_t block = s.q == 8 ? 34 : s.q == 6 ? 210 : 176;
        for (size_t i = 0; i < size; i += block) {
            const __fp16 v = 2e-5*(1 + (rng()%100)/50.), m = 3.1e-4*(1 + (rng()%100)/200.);
            memcpy(b + i + (s.q == 6 ? 208 : 0), &v, 2);
            if (s.q == 5) memcpy(b + i + 2, &m, 2);
        }
        for (int c = 1; c < copies; ++c) memcpy(b + stride*c, b, size);
        float * xf = (float *)x.contents;
        for (size_t i = 0; i < size_t(s.K)*N; ++i) xf[i] = normal(rng)*(rng()%512 ? 1 : 20);
        std::vector<double> ref(size_t(s.M)*N), span(ref.size());
        double * rp = ref.data(), * sp = span.data();
        const uint8_t * wb = b;
        dispatch_apply(s.M, dispatch_get_global_queue(0, 0), ^(size_t r) {
            std::vector<double> row(s.K);
            cpu_row(s.q, wb + r*line, s.K, row.data());
            for (int n = 0; n < N; ++n) { double t = 0, a = 0;
                for (int k = 0; k < s.K; ++k) { const double v = row[k]*xf[size_t(n)*s.K + k]; t += v; a += v*v; }
                rp[size_t(n)*s.M + r] = t; sp[size_t(n)*s.M + r] = std::sqrt(a); }
        });
        std::vector<Kernel> kernels;
        if (s.q == 5) kernels.push_back(N == 4 ? Kernel{"kernel_mul_mv_q5_K_f32_team", 2, 4, 1, true} : Kernel{"kernel_mul_mv_q5_K_f32", 2, 1, 1, true});
        if (s.q == 8) kernels.push_back({"kernel_mul_mv_q8_0_f32_columns_sync", 4, 2, 4, true});
        if (s.q == 6) kernels.push_back({s.K == 256 ? "kernel_mul_mv_q6_K_f32_tokens_halves" : "kernel_mul_mv_q6_K_f32_tokens", 2, 2, 4, true});
        const std::string q = "q" + std::to_string(s.q);
        for (int nsg : {1, 2, 4, 8}) if (nsg*128 <= s.K && [stack.functionNames containsObject:@(("kernel_mp_check_" + std::string(s.q == 8 ? "q8_0" : s.q == 6 ? "q6_K" : "q5_K") + "_" + std::to_string(nsg)).c_str())])
            kernels.push_back({"kernel_mp_check_" + std::string(s.q == 8 ? "q8_0" : s.q == 6 ? "q6_K" : "q5_K") + "_" + std::to_string(nsg), nsg, 32, 16, true});
        for (int v : {1, 2, 3}) { const std::string name = "kernel_mp_round" + std::to_string(v) + "_" + (s.q == 8 ? "q8_0" : s.q == 6 ? "q6_K" : "q5_K") + "_4";
            if (s.K >= 512 && [stack.functionNames containsObject:@(name.c_str())]) kernels.push_back({name, 4, 32, 16, true}); }
        if (argc < 4) { // the register-layout comparison
            kernels.push_back({q + "_half_" + std::to_string(N), 4, 32, N, false});
            kernels.push_back({q + "_fp32_16", 4, 16, 16, false});
        }
        if (s.q == 8 && s.M <= 2048 && [stack.functionNames containsObject:@"kernel_mp_slim_q8_0_4"]) for (int nsg : {4, 8, 16}) if (nsg*128 <= s.K) kernels.push_back({"kernel_mp_slim_q8_0_" + std::to_string(nsg), nsg, 16, 16, true});
        std::vector<std::vector<double>> times(kernels.size());
        std::vector<std::string> notes(kernels.size());
        for (int round = -2; round < rounds; ++round) for (size_t i0 = 0; i0 < kernels.size(); ++i0) {
            const size_t i = (i0 + round + 2)%kernels.size();
            const Kernel & k = kernels[i];
            id<MTLComputePipelineState> p = pipe(k.name, k.nsg, k.old);
            if (p.threadExecutionWidth != 32 || p.maxTotalThreadsPerThreadgroup < 32u*k.nsg) { fprintf(stderr, "%s: threads %lu\n", k.name.c_str(), (unsigned long)p.maxTotalThreadsPerThreadgroup); return 1; }
            if (round == -2) memset(d.contents, 0xff, out*copies);
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:p];
            if (k.old) {
                Old a = {}; a.ne00 = s.K; a.ne01 = s.M; a.ne02 = 1; a.nb00 = block; a.nb01 = line; a.nb02 = a.nb03 = size;
                a.ne10 = s.K; a.ne11 = N; a.ne12 = 1; a.nb10 = 4; a.nb11 = s.K*4ull; a.nb12 = a.nb13 = a.nb11*N;
                a.ne0 = s.M; a.ne1 = N; a.nr0 = k.nr0; a.r2 = a.r3 = 1;
                [e setBytes:&a length:sizeof a atIndex:0];
                [e setThreadgroupMemoryLength:k.nr1 == 16 ? k.nsg*N*128 : 1024 atIndex:0];
            } else {
                Args a{s.K, s.M, N};
                [e setBytes:&a length:sizeof a atIndex:0];
                [e setThreadgroupMemoryLength:k.nsg*k.nr1*32*4 atIndex:0]; // enough for every layout
            }
            [e setBuffer:x offset:0 atIndex:2];
            const int span0 = k.old && k.nr1 != 16 && s.q != 8 ? k.nr0*k.nsg : k.nr0;
            for (int c = 0; c < copies; ++c) {
                [e setBuffer:w offset:stride*c atIndex:1]; [e setBuffer:d offset:out*c atIndex:3];
                [e dispatchThreadgroups:MTLSizeMake((s.M + span0 - 1)/span0, (N + k.nr1 - 1)/k.nr1, 1) threadsPerThreadgroup:MTLSizeMake(32*k.nsg, 1, 1)];
            }
            [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
            if (cb.error) { fprintf(stderr, "%s\n", cb.error.localizedDescription.UTF8String); return 1; }
            if (round >= 0) times[i].push_back(1e6*(cb.GPUEndTime - cb.GPUStartTime)/copies);
            if (round == -2) {
                double err = 0, worst = 0, along = 0, square = 0; size_t bad = 0;
                for (int c = 0; c < copies; ++c) { const float * v = (const float *)((char *)d.contents + out*c);
                    for (size_t o = 0; o < ref.size(); ++o) { const double z = std::fabs(v[o] - ref[o])/(span[o] + 1e-30); if (!(z < 1e-2)) ++bad; err += z*z; worst = std::max(worst, z); along += (v[o] - ref[o])*ref[o]; square += ref[o]*ref[o]; } }
                notes[i] = [NSString stringWithFormat:@"rms %.1e worst %.1e bad %zu shrink %+.1e", std::sqrt(err/ref.size()/copies), worst, bad, along/square].UTF8String;
            }
        }
        for (size_t i = 0; i < kernels.size(); ++i) {
            auto & t = times[i]; std::sort(t.begin(), t.end());
            printf("Q%d %dx%d w%d %-36s sg%d %8.2f us max %.2f %4.0f GB/s %s\n", s.q, s.K, s.M, N, kernels[i].name.c_str(), kernels[i].nsg, t[t.size()/2], t.back(), size/t[t.size()/2]/1e3, notes[i].c_str());
        }
        fflush(stdout);
    }
} }
