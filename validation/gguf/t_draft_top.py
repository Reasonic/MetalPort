"""Test the kernel of build_t_draft_top against sorting, and time it against llama.cpp's.

python -m validation.gguf.t_draft_top build SHADERS OUT    makes OUT/top and OUT/top.metal, processor only. SHADERS: ggml/src/ggml-metal/kernels of b13044
OUT/top OUT/top.metal                                      runs them on the GPU, a second or two
"""
from pathlib import Path
import subprocess
import sys

from .build_t_draft_top import KERNEL, MOST

TOOL = r"""
#import <Metal/Metal.h>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <numeric>
#include <random>
#include <vector>
int main(int, char ** v) { @autoreleasepool {
    id<MTLDevice> d = MTLCreateSystemDefaultDevice(); NSError * e = nil;
    id<MTLLibrary> l = [d newLibraryWithSource:[NSString stringWithContentsOfFile:@(v[1]) encoding:NSUTF8StringEncoding error:nil] options:nil error:&e];
    if (!l) { puts(e.localizedDescription.UTF8String); return 1; }
    id<MTLComputePipelineState> old = [d newComputePipelineStateWithFunction:[l newFunctionWithName:@"kernel_top_k_f32_i32"] error:&e], now = [d newComputePipelineStateWithFunction:[l newFunctionWithName:@"kernel_mp_draft_top"] error:&e];
    if (!old || !now) { puts(e.localizedDescription.UTF8String); return 1; }
    printf("threads %lu and %lu\n", old.maxTotalThreadsPerThreadgroup, now.maxTotalThreadsPerThreadgroup);
    id<MTLCommandQueue> q = [d newCommandQueue]; std::mt19937 r(3); int bad = 0;
    for (int n : {248320, 200000, 16385}) for (int rows : {1, 8}) for (int kind = 0; kind < 6; ++kind) {
        const int k = MOST; id<MTLBuffer> x = [d newBufferWithLength:4ul*n*rows options:0], out = [d newBufferWithLength:4ul*k*rows options:0]; float * f = (float *) x.contents;
        std::normal_distribution<float> normal(-3, 2);
        for (long i = 0; i < long(n)*rows; ++i) f[i] = kind == 0 ? normal(r) : kind == 1 ? float(int(r() % 5)) - 2 : kind == 2 ? float(i % n) : kind == 3 ? -float(i % n) : kind == 4 ? 1.f : r() % 1000 ? -INFINITY : normal(r);
        double ms[2] = {1e9, 1e9};
        for (int which = 0; which < 2; ++which) for (int turn = 0; turn < 12; ++turn) {
            id<MTLCommandBuffer> c = [q commandBuffer]; id<MTLComputeCommandEncoder> b = [c computeCommandEncoder]; [b setComputePipelineState:which ? now : old];
            struct { int a[4]; uint64_t s[3]; int k; } o = {{n, rows, 1, 1}, {4ull*n, 4ull*n*rows, 4ull*n*rows}, k}; struct { int a[2]; uint64_t s; } w = {{n, k}, 4ull*n};
            if (which) [b setBytes:&w length:sizeof(w) atIndex:0]; else { [b setBytes:&o length:sizeof(o) atIndex:0]; [b setThreadgroupMemoryLength:1024 atIndex:0]; [b setThreadgroupMemoryLength:16 atIndex:1]; [b setThreadgroupMemoryLength:16 atIndex:2]; }
            [b setBuffer:x offset:0 atIndex:1]; [b setBuffer:out offset:0 atIndex:2];
            [b dispatchThreadgroups:MTLSizeMake(rows, 1, 1) threadsPerThreadgroup:MTLSizeMake(std::min<size_t>(1024, (which ? now : old).maxTotalThreadsPerThreadgroup), 1, 1)];
            [b endEncoding]; [c commit]; [c waitUntilCompleted];
            if (c.error) { puts(c.error.localizedDescription.UTF8String); return 1; }
            ms[which] = std::min(ms[which], 1000*(c.GPUEndTime - c.GPUStartTime));
            if (turn) continue;
            for (int y = 0; y < rows; ++y) {        // the same tokens as a stable sort
                std::vector<int> all(n), got((int *) out.contents + y*k, (int *) out.contents + (y + 1)*k); std::iota(all.begin(), all.end(), 0); const float * t = f + long(y)*n;
                std::partial_sort(all.begin(), all.begin() + k, all.end(), [&](int a, int b) { return t[a] > t[b] || (t[a] == t[b] && a < b); }); all.resize(k);
                std::vector<int> want = all; if (which && got != want) { ++bad; printf("wrong order: %d columns, row %d, kind %d\n", n, y, kind); }
                std::sort(got.begin(), got.end()); std::sort(want.begin(), want.end()); if (got != want) { ++bad; printf("wrong: kernel %d, %d columns, row %d, kind %d\n", which, n, y, kind); }
            }
        }
        printf("%6d columns, %d rows, kind %d: %.3f instead of %.3f ms\n", n, rows, kind, ms[1], ms[0]);
    }
    printf("%s\n", bad ? "FAILED" : "all right"); return bad != 0;
} }
""".replace("MOST", str(MOST))
ARGS = """#include <metal_stdlib>
using namespace metal;
#define MIN(x, y) ((x) < (y) ? (x) : (y))
struct ggml_metal_kargs_top_k { int ne00, ne01, ne02, ne03; ulong nb01, nb02, nb03; int top_k; };
"""


def shader(folder):
    """llama.cpp's kernel and ours in one file."""
    text = (Path(folder) / "argsort.metal").read_text()
    return ARGS + text[text.index("static inline uint ggml_top_k_f2ui"):text.index("kernel void kernel_topk_moe_f32(")].rpartition("}\n")[0] + "}\n" + KERNEL


def build(folder, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "top.metal").write_text(shader(folder))
    (out / "top.mm").write_text(TOOL)
    subprocess.run(["clang++", "-std=c++17", "-O2", "-fobjc-arc", "-framework", "Foundation", "-framework", "Metal", out / "top.mm", "-o", out / "top"], check=True)


if __name__ == "__main__":
    if len(sys.argv) != 4 or sys.argv[1] != "build":
        sys.exit(__doc__)
    build(*sys.argv[2:])
