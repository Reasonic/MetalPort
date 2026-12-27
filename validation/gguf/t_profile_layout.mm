// Copy of t_decode_layout.mm with half inputs. Print how the matrix hardware spreads register operands over 32 lanes. Diagnostic only.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
#include <cstdlib>
#include <initializer_list>
static const char * SOURCE = R"METAL(
#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
using namespace metal; using namespace mpp::tensor_ops;
template<typename C> void dump(thread C & c, device int * out, ushort lane) {
    if (lane == 0) out[0] = c.get_capacity();
    for (ushort i = 0; i < c.get_capacity() && i < 64; ++i) {
        auto at = c.get_multidimensional_index(i);
        out[64 + (lane*64 + i)] = c.is_valid_element(i) ? int(at[0]) | int(at[1]) << 8 : -1;
    }
}
kernel void layout(device int * out [[buffer(0)]], ushort lane [[thread_index_in_simdgroup]]) {
    matmul2d<matmul2d_descriptor(DM, DN, DK, TL, TR, FAST, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroup> mm;
    auto l = mm.get_left_input_cooperative_tensor<LT, RT, float>();
    auto r = mm.get_right_input_cooperative_tensor<LT, RT, float>();
    auto d = mm.get_destination_cooperative_tensor<decltype(l), decltype(r), float>();
    for (ushort i = 0; i < l.get_capacity(); ++i) { auto at = l.get_multidimensional_index(i); l[i] = LT(int(at[0]*7 + at[1]*3)%5 - 2); }
    for (ushort i = 0; i < r.get_capacity(); ++i) { auto at = r.get_multidimensional_index(i); r[i] = RT(int(at[0]*3 + at[1]*5)%7 - 3); }
    for (ushort i = 0; i < d.get_capacity(); ++i) d[i] = 0;
    mm.run(l, r, d);
    int wrong = 0;
    for (ushort i = 0; i < d.get_capacity(); ++i) { if (!d.is_valid_element(i)) continue; auto at = d.get_multidimensional_index(i); int sum = 0;
        for (int k = 0; k < DK; ++k) sum += (int(TL ? at[1] + k*3 : 0) + (TL ? 0 : int(k*7 + at[1]*3)%5 - 2)) * (TR ? int(k*3 + at[0]*5)%7 - 3 : int(at[0]*3 + k*5)%7 - 3);
        wrong += d[i] != float(sum); }
    out[1] = simd_sum(wrong);
    dump(l, out, lane); dump(r, out + 4096, lane); dump(d, out + 8192, lane);
}
)METAL";
// usage: layout [M N K [transpose bits: 1 left, 2 right, 4 strict]]   no arguments = the strict 16x32x32 layouts
int main(int argc, char ** argv) { @autoreleasepool {
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    id<MTLCommandQueue> queue = [dev newCommandQueue];
    const bool one = argc > 3;
    const int shapes[][3] = {{one ? atoi(argv[1]) : 16, one ? atoi(argv[2]) : 32, one ? atoi(argv[3]) : 32}};
    const char * types[][2] = {{"half","char"},{"char","half"},{"float","char"}};
    for (auto & s : shapes) for (auto & t : types) for (int tr = argc > 4 ? atoi(argv[4]) : one ? 2 : 4; tr <= (one ? (argc > 4 ? atoi(argv[4]) : 2) : 7); ++tr) {
        MTLCompileOptions * o = [MTLCompileOptions new];
        o.languageVersion = (MTLLanguageVersion)((4 << 16) + 0);
        o.preprocessorMacros = @{@"DM":@(s[0]), @"DN":@(s[1]), @"DK":@(s[2]), @"TL":@(tr & 1), @"TR":@(tr >> 1 & 1), @"FAST":@(!(tr >> 2)), @"LT":@(t[0]), @"RT":@(t[1])};
        NSError * error = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:@(SOURCE) options:o error:&error];
        printf("== %dx%dx%d %s*%s tl%d tr%d ", s[0], s[1], s[2], t[0], t[1], tr & 1, tr >> 1 & 1);
        if (!lib) { printf("compile: %.300s\n", error.localizedDescription.UTF8String); continue; }
        id<MTLComputePipelineState> p = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"layout"] error:&error];
        if (!p) { printf("pipeline: %.300s\n", error.localizedDescription.UTF8String); continue; }
        id<MTLBuffer> b = [dev newBufferWithLength:3*4096*4 options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:p]; [e setBuffer:b offset:0 atIndex:0];
        [e dispatchThreadgroups:MTLSizeMake(1,1,1) threadsPerThreadgroup:MTLSizeMake(32,1,1)];
        [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
        printf("wrong products %d\n", ((const int *)b.contents)[1]);
        for (int part = 0; part < 3; ++part) {
            const int * v = (const int *)b.contents + 4096*part;
            printf("  %s capacity %d", part == 0 ? "left" : part == 1 ? "right" : "dest", v[0]);
            for (int lane : {0, 1, 2}) { printf(" | lane %d:", lane); for (int i = 0; i < v[0]; ++i) { int x = v[64 + lane*64 + i]; if (x < 0) printf(" -"); else printf(" %d,%d", x & 255, x >> 8); } }
            printf("\n    first slot by lane:"); for (int lane = 0; lane < 32; ++lane) { int x = v[64 + lane*64]; printf(" %d,%d", x & 255, x >> 8); } printf("\n");
        }
        fflush(stdout);
    }
} }
