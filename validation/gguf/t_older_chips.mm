// Compiles every shader file of a build the way ggml does and makes a pipeline of each kernel that needs no function constants.
// No GPU work. usage: t_older_chips FOLDER_OF_JOINED_FILES [tensor]     Prints failures, and the names of all kernels to FOLDER/names.txt
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>
int main(int argc, char ** argv) { @autoreleasepool {
    id<MTLDevice> d = MTLCreateSystemDefaultDevice(); const bool tensor = argc > 2; NSString * dir = @(argv[1]);
    printf("%s, macOS %s, matrix unit %s\n", d.name.UTF8String, NSProcessInfo.processInfo.operatingSystemVersionString.UTF8String, tensor ? "on" : "off");
    int files = 0, bad = 0, kernels = 0, made = 0, constants = 0; NSMutableArray * names = [NSMutableArray array];
    for (NSString * f in [[NSFileManager.defaultManager contentsOfDirectoryAtPath:dir error:nil] sortedArrayUsingSelector:@selector(compare:)]) { @autoreleasepool {
        if (![f hasSuffix:@".metal"]) continue;
        ++files; NSError * e = nil; MTLCompileOptions * o = [MTLCompileOptions new];
        NSMutableDictionary * macros = [NSMutableDictionary dictionary];
        if ([d supportsFamily:MTLGPUFamilyMetal3] || [d supportsFamily:MTLGPUFamilyApple6]) macros[@"GGML_METAL_HAS_BF16"] = @"1";
        if (tensor) { macros[@"GGML_METAL_HAS_TENSOR"] = @"1"; o.languageVersion = (MTLLanguageVersion) (4 << 16); }
        o.preprocessorMacros = macros;
        NSString * s = [NSString stringWithContentsOfFile:[dir stringByAppendingPathComponent:f] encoding:NSUTF8StringEncoding error:&e];
        id<MTLLibrary> lib = [d newLibraryWithSource:s options:o error:&e];
        if (!lib) { ++bad; printf("FILE %s: %.1500s\n", f.UTF8String, e.localizedDescription.UTF8String); continue; }
        for (NSString * n in lib.functionNames) { @autoreleasepool {
            ++kernels; [names addObject:n]; id<MTLFunction> fn = [lib newFunctionWithName:n];
            if (!fn) { ++constants; continue; }
            if (fn.functionConstantsDictionary.count) { ++constants; continue; }
            NSError * x = nil; id<MTLComputePipelineState> p = [d newComputePipelineStateWithFunction:fn error:&x];
            if (!p) { ++bad; printf("KERNEL %s: %.300s\n", n.UTF8String, x.localizedDescription.UTF8String); } else ++made;
            if (p && [n hasPrefix:@"kernel_mp_"] && p.threadExecutionWidth != 32) printf("WIDTH %s %lu\n", n.UTF8String, (unsigned long) p.threadExecutionWidth);
            if (p && [n hasPrefix:@"kernel_mp_"] && p.maxTotalThreadsPerThreadgroup < 512) printf("THREADS %s %lu\n", n.UTF8String, (unsigned long) p.maxTotalThreadsPerThreadgroup);
        } }
    } }
    [[[names sortedArrayUsingSelector:@selector(compare:)] componentsJoinedByString:@"\n"] writeToFile:[dir stringByAppendingPathComponent:@"names.txt"] atomically:YES encoding:NSUTF8StringEncoding error:nil];
    printf("%d files, %d kernels, %d pipelines, %d need constants, %d failures\n", files, kernels, made, constants, bad);
    return bad != 0;
} }
