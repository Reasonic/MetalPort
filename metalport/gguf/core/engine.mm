// Chip, kernels, the list of ways, and the encoder.
#include "engine.h"
#import <IOKit/IOKitLib.h>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>

namespace core {

void fail(const char * format, ...) {
    va_list list;
    va_start(list, format); vfprintf(stderr, format, list); va_end(list);
    fputc('\n', stderr);
    exit(1);
}

std::vector<Way> & ways() { static std::vector<Way> list; return list; }
std::vector<Order> & orders() { static std::vector<Order> list; return list; }

static int gpu_cores() {
    io_iterator_t all;
    int cores = 0;
    if (IOServiceGetMatchingServices(0, IOServiceMatching("AGXAccelerator"), &all)) return 0;
    for (io_object_t one; (one = IOIteratorNext(all)); IOObjectRelease(one)) {
        id n = CFBridgingRelease(IORegistryEntrySearchCFProperty(one, kIOServicePlane, CFSTR("gpu-core-count"), kCFAllocatorDefault, kIORegistryIterateRecursively));
        if ([n isKindOfClass:NSNumber.class]) cores = [n intValue];
    }
    IOObjectRelease(all);
    return cores;
}

Engine::Engine(const std::vector<std::string> & folders) {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    need(device, "no Metal");
    chip.device = device;
    for (int family = 1; family < 20; ++family) if ([device supportsFamily:MTLGPUFamily(MTLGPUFamilyApple1 + family - 1)]) chip.family = family;
    chip.matrices = chip.family >= 7;
    chip.unit = chip.family >= 10;
    chip.cores = gpu_cores();
    chip.threadgroup = int(device.maxThreadgroupMemoryLength);
    queue = [device newCommandQueue];
    trace = getenv("CORE_TRACE");
    NSString * common = nil;
    NSFileManager * files = NSFileManager.defaultManager;
    for (const auto & folder : folders) {
        NSString * at = @(folder.c_str());
        NSArray<NSString *> * names = [[files contentsOfDirectoryAtPath:at error:nil] sortedArrayUsingSelector:@selector(compare:)];
        if (!names) fail("no folder %s", folder.c_str());
        if (!common) common = [NSString stringWithContentsOfFile:[at stringByAppendingPathComponent:@"core.metal"] encoding:NSUTF8StringEncoding error:nil];
        need(common, "core.metal has to be in the first folder");
        for (NSString * name in names) {
            if (![name.pathExtension isEqual:@"metal"] || [name isEqual:@"core.metal"]) continue;
            NSString * text = [NSString stringWithContentsOfFile:[at stringByAppendingPathComponent:name] encoding:NSUTF8StringEncoding error:nil];
            NSError * error = nil;
            id<MTLLibrary> library = [device newLibraryWithSource:[NSString stringWithFormat:@"%@\n#line 1\n%@", common, text] options:[MTLCompileOptions new] error:&error];
            if (!library) { fprintf(stderr, "%s is left out: %s\n", name.UTF8String, error.localizedDescription.UTF8String); continue; }
            for (NSString * function in library.functionNames) where[function.UTF8String] = libraries.size();
            libraries.push_back(library);
        }
    }
}

bool Engine::has(const Way & way) const {
    for (const auto & f : way.functions) if (!where.count(f)) return false;
    return true;
}

id<MTLComputePipelineState> Engine::pipeline(std::string_view function) {
    need(rows > 0 && rows <= 64, "number of rows");
    thread_local std::string name;
    name = function;
    auto & known = made[rows];
    if (auto it = known.find(name); it != known.end()) return it->second;
    const auto at = where.find(name);
    if (at == where.end()) fail("no kernel %s", name.c_str());
    MTLFunctionConstantValues * values = [MTLFunctionConstantValues new];
    [values setConstantValue:&rows type:MTLDataTypeInt atIndex:0];
    NSError * error = nil;
    id<MTLFunction> f = [libraries[at->second] newFunctionWithName:@(name.c_str()) constantValues:values error:&error];
    id<MTLComputePipelineState> p = f ? [chip.device newComputePipelineStateWithFunction:f error:&error] : nil;
    if (!p) fail("%s: %s", name.c_str(), error.localizedDescription.UTF8String);
    return known[name] = p;
}

id<MTLBuffer> Engine::room(size_t bytes) {
    id<MTLBuffer> b = [chip.device newBufferWithLength:(bytes + 16383)/16384*16384 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
    if (!b) fail("no memory for %.1f MB", bytes/1e6);
    return b;
}

void Engine::report() {
    double sum = 0;
    for (const auto & [name, t] : times) { printf("  %-32s%6d x %8.1f us = %8.2f ms\n", name.c_str(), t.second, t.first/t.second*1e6, t.first*1e3); sum += t.first; }
    if (!times.empty()) printf("  together %.2f ms, every step alone\n", sum*1e3);
    times.clear();
}

void Encoder::step(const char * name, const char * function, std::initializer_list<Span> spans, MTLSize groups, MTLSize threads, const void * bytes, size_t size) {
    id<MTLComputePipelineState> p = engine->pipeline(function);
    if (p.maxTotalThreadsPerThreadgroup < threads.width*threads.height*threads.depth) fail("%s: too many threads in a group", function);
    id<MTLCommandBuffer> alone = nil;
    auto to = enc;
    if (engine->trace) { alone = [engine->queue commandBuffer]; to = [alone computeCommandEncoder]; }
    [to setComputePipelineState:p];
    if (alone || !steps) [to setBuffer:engine->check.buffer offset:engine->check.at atIndex:0];
    int i = 1;
    for (const auto & s : spans) { if (s.buffer) [to setBuffer:s.buffer offset:s.at atIndex:i]; ++i; }
    if (size) [to setBytes:bytes length:size atIndex:30];
    [to dispatchThreadgroups:groups threadsPerThreadgroup:threads];
    ++steps;
    open = true;
    if (!alone) return;
    [to endEncoding]; [alone commit]; [alone waitUntilCompleted];
    if (alone.error) fail("%s: %s", name, alone.error.localizedDescription.UTF8String);
    auto & t = engine->times[name];
    t.first += alone.GPUEndTime - alone.GPUStartTime; ++t.second;
}

void Encoder::wait() {
    if (!open) return;
    open = false; ++waits;
    if (!engine->trace) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

}  // namespace core
