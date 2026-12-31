"""Test the kernels of build_t_draft_copy on made-up weights: the copy, the search and the exact scores against the processor, and the time against today's product.

python -m validation.gguf.t_draft_copy OUT        makes OUT/copy and OUT/copy.metal, processor only
OUT/copy OUT/copy.metal [K M]                    runs them on the GPU, some seconds. The rough and today's product are only right on a chip with a matrix unit.
"""
from pathlib import Path
import subprocess
import sys

from . import build_t_draft_copy as copied, build_t_unit_rows as rows

TOOL = r"""
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <vector>
int main(int argc, char ** v) { @autoreleasepool {
    id<MTLDevice> d = MTLCreateSystemDefaultDevice(); NSError * e = nil; MTLCompileOptions * o = [MTLCompileOptions new];
    if (@available(macOS 26.0, *)) o.languageVersion = MTLLanguageVersion4_0;
    id<MTLLibrary> l = [d newLibraryWithSource:[NSString stringWithContentsOfFile:@(v[1]) encoding:NSUTF8StringEncoding error:nil] options:o error:&e];
    if (!l) { puts(e.localizedDescription.UTF8String); return 1; }
    const int K = argc > 3 ? atoi(v[2]) : 6656, M = argc > 3 ? atoi(v[3]) : 202048, N = 16, B = K/256, WORDS = 256, ROOM = @ROOM@; const long tiles = long(M/32)*B; const bool unit = [d supportsFamily:(MTLGPUFamily) 1010];
    id<MTLComputePipelineState> p[5]; const char * names[5] = {"small_copy", "unit_rows_small", "small_pick", "small_exact", "unit_rows_tiles"};
    for (int i = 0; i < 5; ++i) { p[i] = [d newComputePipelineStateWithFunction:[l newFunctionWithName:[NSString stringWithFormat:@"kernel_mp_%s", names[i]]] error:&e]; if (!p[i]) { printf("%s: %s\n", names[i], e.localizedDescription.UTF8String); return 1; } }
    const auto buf = [&](size_t n) { return [d newBufferWithLength:n options:0]; };
    id<MTLBuffer> w = buf(tiles*4224), copy = buf(tiles*2176), x = buf(2l*K*N), steps = buf(4*N), rough = buf(4l*M*N), full = buf(4l*M*N), list = buf(4*ROOM*N);
    std::mt19937 r(3); std::normal_distribution<float> normal; auto * wb = (uint8_t *) w.contents; auto * xh = (__fp16 *) x.contents; auto * st = (float *) steps.contents;
    // Codes near the middle, as in real weights
    for (long t = 0; t < tiles; ++t) { auto * at = wb + t*4224; for (int i = 0; i < 4096; i += 4) { uint32_t a = r(), b = r(); uint32_t s = (a & 0x77777777) + (b & 0x77777777); memcpy(at + i, &s, 4); }
        for (int i = 0; i < 32; ++i) { const __fp16 pair[2] = {__fp16(0.002f*(1 + (r()%8)/8.f)), 0}; __fp16 z[2] = {pair[0], __fp16(7*float(pair[0]))}; memcpy(at + 4096 + 4*i, z, 4); } }
    for (long i = 0; i < long(K)*N; ++i) xh[i] = __fp16(normal(r)*(i % 97 == 5 ? 10 : 1)); for (int n = 0; n < N; ++n) st[n] = 1 + n%3;
    const auto weight = [&](int m, int c, bool upper) { const uint8_t * at = wb + (long(m/32)*B + c/256)*4224; const int g = c%256/64, i = c%64, code = at[g*1024 + m%32*32 + i%32] >> (i < 32 ? 0 : 4) & 15; __fp16 s[2]; memcpy(s, at + 4096 + m%32*4, 4); return double(s[0])*(upper ? (code & 12) + 1.5 : code) - double(s[1]); };
    const auto right = [&](int n, int m, bool upper) { double sum = 0; for (int c = 0; c < K; ++c) sum += weight(m, c, upper)*xh[long(n)*K + c]; return sum*st[n]; };
    // Beside the weights: rows that give this input a high score, as real words do
    for (int n = 0; n < N; ++n) for (int j = 0; j < 20; ++j) { const int m = (n*7919 + j*104729)%M; for (int c = 0; c < K; ++c) { uint8_t * at = wb + (long(m/32)*B + c/256)*4224 + c%256/64*1024 + m%32*32 + c%32; const int low = c%64 < 32 ? 0 : 4; int code = *at >> low & 15; if (int(r()%100) < 30 - j) code = std::clamp(code + (xh[long(n)*K + c] > 0 ? 3 : -3), 0, 15); *at = uint8_t((*at & ~(15 << low)) | code << low); } }
    id<MTLCommandQueue> q = [d newCommandQueue]; int args[4] = {K, M, N, WORDS}; double ms[5];
    for (int k = 0; k < 5; ++k) { ms[k] = 1e9; for (int turn = 0; turn < (k ? 15 : 2); ++turn) {
        id<MTLCommandBuffer> c = [q commandBuffer]; id<MTLComputeCommandEncoder> b = [c computeCommandEncoder]; [b setComputePipelineState:p[k]]; [b setBytes:args length:16 atIndex:0];
        const auto set = [&](std::initializer_list<id<MTLBuffer>> all) { int i = 1; for (auto a : all) [b setBuffer:a offset:0 atIndex:i++]; };
        const auto go = [&](MTLSize g, int threads) { [b dispatchThreadgroups:g threadsPerThreadgroup:MTLSizeMake(threads, 1, 1)]; };
        if (k == 0) { set({w, copy}); go(MTLSizeMake(tiles, 1, 1), 256); }
        if (k == 1) { set({copy, x, rough, steps}); [b setThreadgroupMemoryLength:8*32*4*N atIndex:0]; go(MTLSizeMake(M/32, 1, 1), 256); }
        if (k == 2) { set({rough, list}); go(MTLSizeMake(N, 1, 1), std::min<int>(1024, p[2].maxTotalThreadsPerThreadgroup)); }
        if (k == 3) { set({w, x, full, steps, list}); go(MTLSizeMake(ROOM/8, N, 1), 256); }
        if (k == 4) { set({w, x, full, steps}); [b setThreadgroupMemoryLength:8*32*4*N atIndex:0]; go(MTLSizeMake(M/32, 1, 1), 256); }
        [b endEncoding]; [c commit]; [c waitUntilCompleted]; if (c.error) { puts(c.error.localizedDescription.UTF8String); return 1; }
        ms[k] = std::min(ms[k], 1000*(c.GPUEndTime - c.GPUStartTime)); }
        const auto * f = (const float *) (k == 1 ? rough : full).contents; const auto * ids = (const uint32_t *) list.contents;
        if (k == 0) { long bad = 0; const auto * cb = (const uint8_t *) copy.contents; for (int i = 0; i < 200000; ++i) { const int m = r()%M, c = r()%K, g = c%256/64, col = c%32; const uint8_t * at = cb + (long(m/32)*B + c/256)*2176;
                const int byte = at[g*512 + m%32*16 + col/4*2 + col%4/2], two = byte >> (col%2*2 + (c%64 < 32 ? 0 : 4)) & 3; bad += two != (wb[(long(m/32)*B + c/256)*4224 + g*1024 + m%32*32 + col] >> (c%64 < 32 ? 0 : 4) & 15) >> 2; bad += memcmp(at + 2048 + m%32*4, wb + (long(m/32)*B + c/256)*4224 + 4096 + m%32*4, 4) != 0; }
            printf("copy: %s\n", bad ? "WRONG" : "right"); }
        if (k == 1 || k == 4) { double diff = 0, all = 0; for (int i = 0; i < 400; ++i) { const int n = i%N, m = i < 200 ? r()%M : (n*7919 + i%20*104729)%M; const double a = right(n, m, k == 1); diff += (a - f[long(n)*M + m])*(a - f[long(n)*M + m]); all += a*a; }
            const double off = std::sqrt(diff/all); printf("%s product: %s, error %.1e\n", k == 1 ? "rough" : "today's", off < 3e-3 ? "right" : unit ? "WRONG" : "not for this chip", off); }
        if (k == 1 && !unit) { auto * to = (float *) rough.contents; for (int n = 0; n < N; ++n) { for (int m = 0; m < M; ++m) to[long(n)*M + m] = normal(r); for (int j = 0; j < 20; ++j) { const int m = (n*7919 + j*104729)%M; to[long(n)*M + m] = 30 - j; } } }
        if (k == 2) { long lost = 0, few = 1e9, most = 0; const auto * s = (const float *) rough.contents; for (int n = 0; n < N; ++n) { std::vector<uint32_t> got(ids + n*ROOM, ids + (n + 1)*ROOM), best(M); got.erase(std::remove(got.begin(), got.end(), UINT32_MAX), got.end()); std::sort(got.begin(), got.end());
                lost += std::adjacent_find(got.begin(), got.end()) != got.end(); few = std::min<long>(few, got.size()); most = std::max<long>(most, got.size()); for (int m = 0; m < M; ++m) best[m] = m; std::partial_sort(best.begin(), best.begin() + WORDS, best.end(), [&](int a, int b) { return s[long(n)*M + a] > s[long(n)*M + b]; });
                for (int i = 0; i < WORDS; ++i) lost += !std::binary_search(got.begin(), got.end(), best[i]); } printf("search: %s, %ld to %ld words, %ld of the best missing\n", lost ? "WRONG" : "right", few, most, lost); }
        if (k == 3) { double diff = 0, all = 0; for (int i = 0; i < 400; ++i) { const int n = i%N; const uint32_t m = ids[n*ROOM + r()%WORDS]; const double a = right(n, m, false); diff += (a - f[long(n)*M + m])*(a - f[long(n)*M + m]); all += a*a; } const double off = std::sqrt(diff/all); printf("exact scores: %s, error %.1e\n", off < 1e-4 ? "right" : "WRONG", off); }
    }
    printf("ms: copy %.2f, rough product %.3f, search %.3f, exact scores %.3f, together %.3f; today's product %.3f\n", ms[0], ms[1], ms[2], ms[3], ms[1] + ms[2] + ms[3], ms[4]);
} }
""".replace("@ROOM@", str(copied.ROOM))


def shader():
    return """#include <metal_stdlib>
#include <metal_tensor>
#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>
#define GGML_METAL_HAS_TENSOR
#define FOR_UNROLL(x) _Pragma("clang loop unroll(full)") for (x)
using namespace metal;
""" + copied.shader(rows.kernels(rows.USED)) + copied.KERNELS


def build(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "copy.metal").write_text(shader())
    (out / "copy.mm").write_text(TOOL)
    subprocess.run(["clang++", "-std=c++17", "-O2", "-fobjc-arc", "-framework", "Foundation", "-framework", "Metal", out / "copy.mm", "-o", out / "copy"], check=True)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    build(sys.argv[1])
