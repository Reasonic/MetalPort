// Do kernel files compile for older systems? As the engine compiles them, at run time, but for the Metal of macOS 13, 14 and 15. Nothing runs on the chip.
// clang++ -std=c++20 -O2 -fobjc-arc -framework Foundation -framework Metal validation/gguf/core/t_core_compile.mm -o t_core_compile
// ./t_core_compile metalport/gguf/core muse/feed.metal muse/table.metal
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#include <cstdio>

static NSString * text_of(NSString * folder, NSString * name) {
    NSString * text = [NSString stringWithContentsOfFile:[folder stringByAppendingPathComponent:name] encoding:NSUTF8StringEncoding error:nil];
    if (!text) { printf("cannot read %s\n", name.UTF8String); exit(1); }
    return text;
}
int main(int argc, char ** argv) { @autoreleasepool {
    if (argc < 3) { puts("usage: t_core_compile FOLDER FILE.metal ..."); return 2; }
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    if (!device) { puts("no Metal"); return 1; }
    NSString * folder = @(argv[1]), * common = text_of(folder, @"core.metal");
    NSRegularExpression * include = [NSRegularExpression regularExpressionWithPattern:@"^#include \"([^\"]+)\"$" options:NSRegularExpressionAnchorsMatchLines error:nil];
    const struct { MTLLanguageVersion version; const char * name; } all[] = {{MTLLanguageVersion3_0, "3.0 (macOS 13)"}, {MTLLanguageVersion3_1, "3.1 (macOS 14)"}, {MTLLanguageVersion3_2, "3.2 (macOS 15)"}};
    int bad = 0, good = 0;
    for (int i = 2; i < argc; ++i) {
        NSString * text = text_of(folder, @(argv[i]));
        for (NSTextCheckingResult * r; (r = [include firstMatchInString:text options:0 range:NSMakeRange(0, text.length)]);)
            text = [text stringByReplacingCharactersInRange:r.range withString:text_of(folder, [text substringWithRange:[r rangeAtIndex:1]])];
        text = [NSString stringWithFormat:@"%@\n#line 1\n%@", common, text];
        for (const auto & v : all) {
            MTLCompileOptions * o = [MTLCompileOptions new];
            o.languageVersion = v.version;
            NSError * error = nil;
            id<MTLLibrary> l = [device newLibraryWithSource:text options:o error:&error];
            const bool ok = l && l.functionNames.count;
            ok ? ++good : ++bad;
            printf("%s, Metal %s: %s\n", argv[i], v.name, ok ? [NSString stringWithFormat:@"%lu kernels", (unsigned long) l.functionNames.count].UTF8String : error ? error.localizedDescription.UTF8String : "WRONG, no kernels in it");
        }
    }
    printf("%d of %d compile\n", good, good + bad);
    return bad != 0;
} }
