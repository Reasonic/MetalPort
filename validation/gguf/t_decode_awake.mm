// Keeps the GPU from slowing down: one small kernel, a pause, again. args: pause in us, loop count of the kernel, threadgroups of 1,024. Ends with its parent's stdin.
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <atomic>
#include <thread>
#include <unistd.h>
int main(int argc, char ** argv) {
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        NSError * error = nil;
        id<MTLLibrary> lib = [dev newLibraryWithSource:@"#include <metal_stdlib>\nusing namespace metal;\nkernel void spin(device float * x, constant int & n, uint i [[thread_position_in_grid]]) { float v = x[i]; for (int k = 0; k < n; ++k) v = fma(v, 0.999f, 0.001f); x[i] = v; }" options:nil error:&error];
        if (!lib) { fprintf(stderr, "%s\n", error.localizedDescription.UTF8String); return 1; }
        id<MTLComputePipelineState> spin = [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"spin"] error:&error];
        id<MTLBuffer> x = [dev newBufferWithLength:4*1024*1024 options:MTLResourceStorageModeShared];
        const int pause = atoi(argv[1]), loops = atoi(argv[2]), groups = atoi(argv[3]);
        std::atomic<bool> stop{false};
        std::thread wait([&] { char c; while (read(0, &c, 1) > 0) {} stop = true; });
        double busy = 0; long runs = 0;
        while (!stop) @autoreleasepool {
            id<MTLCommandBuffer> cb = [queue commandBuffer];
            id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
            [e setComputePipelineState:spin];
            [e setBuffer:x offset:0 atIndex:0];
            [e setBytes:&loops length:4 atIndex:1];
            [e dispatchThreadgroups:MTLSizeMake(groups, 1, 1) threadsPerThreadgroup:MTLSizeMake(1024, 1, 1)];
            [e endEncoding];
            [cb commit];
            [cb waitUntilCompleted];
            busy += (cb.GPUEndTime - cb.GPUStartTime)*1e6; ++runs;
            if (pause) usleep(pause);
        }
        wait.join();
        printf("awake: %ld runs, %.0f us each\n", runs, busy/runs);
    }
}
