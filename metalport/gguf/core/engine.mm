// Chip, kernels, the list of ways, and the encoder.
#include "engine.h"
#include "unit_check.h"
#import <IOKit/IOKitLib.h>
#include <algorithm>
#include <chrono>
#include <cstdarg>
#include <cstdio>
#include <cstdlib>
#include <mach/mach.h>
#include <sys/sysctl.h>
#include <thread>

namespace core {

void fail(const char * format, ...) {
    char text[1024];
    va_list list;
    va_start(list, format); vsnprintf(text, sizeof(text), format, list); va_end(list);
    if (fail_throws) throw Failure(text);
    fprintf(stderr, "%s\n", text);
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

bool strict = false;

Register::Register(Way w) {
    w.used = std::make_shared<std::atomic<uint64_t>>(0);
    w.encode = [encode = std::move(w.encode), used = w.used](Encoder & e, const Layer & l, const Places & p, int rows) {
        if (!e.engine->walking) *used |= rows < 64 ? uint64_t(1) << rows : 1;
        encode(e, l, p, rows);
    };
    auto plain = [](const Way & x) { const std::string n = x.name; return n.size() > 6 && n.compare(n.size() - 6, 6, ".plain") == 0; };
    auto & all = ways();
    all.insert(plain(w) ? all.end() : std::find_if(all.begin(), all.end(), plain), std::move(w));
}

static NSString * text_of(const std::string & path) {
    NSString * text = [NSString stringWithContentsOfFile:@(path.c_str()) encoding:NSUTF8StringEncoding error:nil];
    if (!text) fail("A file of the new engine is missing: %s", path.c_str() + (path.rfind('/') == std::string::npos ? 0 : path.rfind('/') + 1));
    return text;
}

Engine::Engine(const std::vector<std::string> & folders) {
    id<MTLDevice> device = MTLCreateSystemDefaultDevice();
    need(device, "This Mac has no graphics chip for Metal");
    need(!folders.empty(), "no folder with kernels");
    chip.device = device;
    for (int family = 1; family < 20; ++family) if ([device supportsFamily:MTLGPUFamily(MTLGPUFamilyApple1 + family - 1)]) chip.family = family;
    chip.cores = gpu_cores();
    // For tests: this chip plays an older one. CORE_AS=7,8 is an M1, 8,10 an M2, 9,10 an M3 or M4. Never a newer one than it is
    if (const char * v = getenv("CORE_AS")) { int family = 0, cores = 0; need(sscanf(v, "%d,%d", &family, &cores) == 2, "CORE_AS=family,cores"); chip.family = std::min(chip.family, family); chip.cores = cores; }
    need(chip.family >= 7, "The new engine needs a Mac with an M1 or a later chip");
    chip.matrices = chip.family >= 7;
    chip.unit = chip.family >= 10;
    chip.threadgroup = int(device.maxThreadgroupMemoryLength);
    queue = [device newCommandQueue];
    fence = [device newFence];
    ready = std::make_unique<Resident>(device);
    trace = getenv("CORE_TRACE");
    if (const char * v = getenv("CORE_MODELS")) models = v;
    if (getenv("CORE_PARTS") && !trace) {
        need([device supportsCounterSampling:MTLCounterSamplingPointAtStageBoundary], "this chip has no time stamps");
        for (id<MTLCounterSet> set in device.counterSets) if ([set.name isEqual:MTLCommonCounterSetTimestamp]) {
            MTLCounterSampleBufferDescriptor * d = [MTLCounterSampleBufferDescriptor new];
            d.counterSet = set; d.storageMode = MTLStorageModeShared; d.sampleCount = 2048;
            NSError * error = nil;
            stamps = [device newCounterSampleBufferWithDescriptor:d error:&error];
            if (!stamps) fail("no time stamps: %s", error.localizedDescription.UTF8String);
        }
        need(stamps, "no time stamps");
    }
    NSString * common = text_of(folders[0] + "/core.metal");
    NSRegularExpression * include = [NSRegularExpression regularExpressionWithPattern:@"^#include \"([^\"]+)\"$" options:NSRegularExpressionAnchorsMatchLines error:nil];
    std::vector<std::string> all;
    const auto add = [&](const std::string & f) { if (std::find(all.begin(), all.end(), f) == all.end()) all.push_back(f); };
    for (const auto & folder : folders) {
        add(folder);
        for (NSString * name in [[NSFileManager.defaultManager contentsOfDirectoryAtPath:@(folder.c_str()) error:nil] sortedArrayUsingSelector:@selector(compare:)]) {
            const std::string inner = folder + "/" + name.UTF8String;
            BOOL is = NO;
            if (![name isEqual:@"tests"] && [NSFileManager.defaultManager fileExistsAtPath:@(inner.c_str()) isDirectory:&is] && is) add(inner);
        }
    }
    std::vector<std::pair<std::string, NSString *>> sources;
    for (const auto & folder : all) {
        NSArray<NSString *> * names = [[NSFileManager.defaultManager contentsOfDirectoryAtPath:@(folder.c_str()) error:nil] sortedArrayUsingSelector:@selector(compare:)];
        if (!names) fail("A folder of the new engine is missing");
        for (NSString * name in names) {
            if (![name.pathExtension isEqual:@"metal"] || [name isEqual:@"core.metal"]) continue;
            NSString * text = text_of(folder + "/" + name.UTF8String);
            for (NSTextCheckingResult * r; (r = [include firstMatchInString:text options:0 range:NSMakeRange(0, text.length)]);)
                text = [text stringByReplacingCharactersInRange:r.range withString:text_of(folders[0] + "/" + [text substringWithRange:[r rangeAtIndex:1]].UTF8String)];
            sources.push_back({name.UTF8String, [NSString stringWithFormat:@"%@\n#line 1\n%@", common, text]});
        }
    }
    if (@available(macOS 13.3, *)) device.shouldMaximizeConcurrentCompilation = YES;
    std::vector<id<MTLLibrary>> made(sources.size());
    std::vector<NSString *> errors(sources.size());
    auto * to = made.data(); auto * wrong = errors.data(); const auto * from = sources.data();
    // For tests: kernels are compiled as on an older macOS, which knows less. 300 is macOS 13, 301 is 14, 302 is 15
    const int language = getenv("CORE_METAL") ? atoi(getenv("CORE_METAL")) : 0;
    dispatch_apply(sources.size(), DISPATCH_APPLY_AUTO, ^(size_t i) {
        NSError * error = nil;
        MTLCompileOptions * options = [MTLCompileOptions new];
        if (language) options.languageVersion = MTLLanguageVersion(language/100 << 16 | language%100);
        to[i] = [device newLibraryWithSource:from[i].second options:options error:&error];
        if (!to[i]) wrong[i] = error.localizedDescription ?: @"no reason given";
    });
    int missing = 0;
    for (size_t i = 0; i < sources.size(); ++i) {
        if (!made[i]) { fprintf(stderr, "%s is left out: %s\n", sources[i].first.c_str(), errors[i].UTF8String); ++missing; notes += (notes.empty() ? "" : ", ") + sources[i].first; continue; }
        for (NSString * function in made[i].functionNames) if (!where.emplace(function.UTF8String, libraries.size()).second) fail("two kernels have the name %s", function.UTF8String);
        libraries.push_back(made[i]);
    }
    if (strict && missing) fail("NOT GOOD: %d of the kernel files don't compile, so other ways would be tested", missing);
    need(!libraries.empty(), "None of the new engine's kernels can be compiled on this Mac");
    // An older macOS can't compile all of them, that is known. Where all of them did compile when the engine was tested, a missing one means a way that nobody measured, maybe a very slow one:
    // without its matrix unit's files an M5 is left with the plain ways. Then another engine should answer
    bool known = chip.unit;
    if (@available(macOS 26.0, *)) known = known || !language;
    if (missing && known) fail("These kernel files of the new engine don't compile on this Mac: %s", notes.c_str());
    const int test = getenv("CORE_UNIT_CHECK") ? atoi(getenv("CORE_UNIT_CHECK")) : 0;
    if (chip.unit || test) checking = std::async(std::launch::async, [this, test] {
        const auto from = std::chrono::steady_clock::now();
        auto wrong = unit_check(*this, test == 2 ? UnitLoad::turned : test > 2 ? UnitLoad::each : UnitLoad::ours, std::max(0, test - 2));
        checked = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - from).count();
        return wrong;
    });
}
Engine::~Engine() { over = true; wait(); if (checking.valid()) checking.wait(); }

void Engine::certain() {
    if (checking.valid()) {
        const auto from = std::chrono::steady_clock::now();
        unfit = checking.get();
        waited = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - from).count();
        if (getenv("CORE_LATE")) fprintf(stderr, "the matrix unit's check took %.1f ms, and %.1f of them somebody waited\n", checked, waited);
    }
    if (!unfit.empty()) fail("The new engine's kernels don't work on this Mac: %s", unfit.c_str());
}

bool Engine::has(const Way & way) const {
    for (const auto & f : way.functions) if (!where.count(f)) return false;
    return true;
}

// On any thread: it only reads what the constructor left
void Engine::make(Coming & c) {
    std::call_once(c.once, [&] { @autoreleasepool {
        const auto & [name, rows] = c.need;
        const auto at = where.find(name);
        if (at == where.end()) { c.error = "no kernel " + name; return; }
        MTLFunctionConstantValues * values = [MTLFunctionConstantValues new];
        [values setConstantValue:&rows type:MTLDataTypeInt atIndex:0];
        NSError * error = nil;
        id<MTLFunction> f = [libraries[at->second] newFunctionWithName:@(name.c_str()) constantValues:values error:&error];
        c.state = f ? [chip.device newComputePipelineStateWithFunction:f error:&error] : nil;
        if (!c.state) c.error = name + ": " + (error.localizedDescription ?: @"no reason given").UTF8String;
    } });
}
void Engine::prepare(const std::vector<Need> & more) {
    for (const auto & n : more) note(n.first.c_str(), n.second);
    // 0: every kernel is made when it is first needed. 1: in the background on nearly all cores. 2: on half of them, behind everything else.
    // M4 Max, kernels that the system had never seen, 180 tokens: first word and the round behind it 1,060 + 400 | 910 + 60 | 910 + 60 ms, loading 4.2 | 4.4 | 4.2 s. From the second start on the system
    // has them stored, and all three are the same
    static const int way = getenv("CORE_PREPARE") ? atoi(getenv("CORE_PREPARE")) : 2;
    if (!way) { wanted.clear(); return; }
    const auto list = std::make_shared<std::vector<std::shared_ptr<Coming>>>();
    for (const auto & n : wanted) {
        if (const auto it = made.find(n.second); it != made.end() && it->second.count(n.first)) continue;
        auto c = std::make_shared<Coming>();
        c->need = n;
        coming[n] = c;
        list->push_back(c);
    }
    wanted.clear();
    if (list->empty()) return;
    prepared += int(list->size());
    const auto next = std::make_shared<std::atomic<size_t>>(0);
    const long cores = long(NSProcessInfo.processInfo.activeProcessorCount);
    const size_t makers_at_once = std::min(list->size(), size_t(std::max(1L, way == 2 ? cores/2 : cores - 1)));
    for (size_t i = 0; i < makers_at_once; ++i) dispatch_group_async(makers, dispatch_get_global_queue(way == 2 ? QOS_CLASS_UTILITY : QOS_CLASS_USER_INITIATED, 0), ^{
        for (size_t k; !over && (k = (*next)++) < list->size();) make(*(*list)[k]);
    });
}
void Engine::wait() { dispatch_group_wait(makers, DISPATCH_TIME_FOREVER); }
void Engine::sure() {
    wait();
    for (const auto & [need, c] : coming) if (!c->error.empty()) fail("The new engine's kernels don't work on this Mac: %s", c->error.c_str());
    // older chips allow some kernels fewer threads in a group, and all kernels are written for groups of 32 lanes
    for (const auto & [need, c] : coming) {
        if (c->state.threadExecutionWidth != 32) fail("The new engine's kernels don't work on this Mac: %s runs %d lanes at a time, not 32", need.first.c_str(), int(c->state.threadExecutionWidth));
        if (const auto n = in_group.find(need); n != in_group.end() && n->second > c->state.maxTotalThreadsPerThreadgroup) fail("The new engine's kernels don't work on this Mac: %s needs %zu threads in a group, and %zu are possible", need.first.c_str(), n->second, size_t(c->state.maxTotalThreadsPerThreadgroup));
    }
}

// What all programs together have from the graphics chip's driver, and how much of it is fixed in memory at the moment. 0 where macOS doesn't say
static void lent(double & all, double & fixed) {
    all = fixed = 0;
    io_iterator_t chips;
    if (IOServiceGetMatchingServices(0, IOServiceMatching("IOAccelerator"), &chips)) return;
    for (io_object_t one; (one = IOIteratorNext(chips)); IOObjectRelease(one)) {
        id d = CFBridgingRelease(IORegistryEntryCreateCFProperty(one, CFSTR("PerformanceStatistics"), kCFAllocatorDefault, 0));
        if (![d isKindOfClass:NSDictionary.class]) continue;
        id a = d[@"Alloc system memory"], u = d[@"In use system memory"];
        if ([a isKindOfClass:NSNumber.class] && [u isKindOfClass:NSNumber.class]) { all += [a doubleValue]; fixed += [u doubleValue]; }
    }
    IOObjectRelease(chips);
}

// What a model can have in bytes: unused pages, files that can be read again, and half of the other programs' memory, which the system packs together. Two things don't count:
// - another model at rest. Its weights lie among the programs' pages then, but they can't be packed (Muse on an M4 Max: 17.3 GB). The driver knows them: lent, and not fixed
// - 3 GB, which the system, the other programs and this model's own work and chats need beside the weights
// Pages read ahead are in free_count and in external_page_count, so they are taken off once.
static double free_memory(double & others) {
    vm_statistics64_data_t v;
    mach_msg_type_number_t n = HOST_VM_INFO64_COUNT;
    const mach_port_t host = mach_host_self();
    const bool ok = host_statistics64(host, HOST_VM_INFO64, (host_info64_t) &v, &n) == KERN_SUCCESS;
    mach_port_deallocate(mach_task_self(), host);
    double fixed;
    lent(others, fixed);
    if (!ok) return 1e18;
    const double page = double(vm_page_size), programs = std::max(0.0, double(v.internal_page_count)*page - std::max(0.0, others - fixed));
    return std::max(0.0, (double(v.free_count) - double(v.speculative_count) + double(v.external_page_count) + double(v.purgeable_count))*page + 0.5*programs - 3e9);
}
void Engine::enough(size_t bytes) const {
    const double wanted = double(bytes + later), most = double(chip.device.recommendedMaxWorkingSetSize), used = double(chip.device.currentAllocatedSize);
    double limit = most ? most - used : 1e18, left = 0, others = 0, said[2] = {0, 0};
    const bool test = getenv("CORE_MEMORY") && sscanf(getenv("CORE_MEMORY"), "%lf,%lf", said, said + 1) == 2;       // for tests: GB that the chip may use, and that are free
    if (test) limit = said[0]*1e9;
    if (wanted > limit) fail("This model needs %.1f GB, and this Mac's graphics chip can use %.1f GB", wanted/1e9, std::max(0.0, limit)/1e9);
    // a program that has just ended may not have given everything back yet
    for (int i = 0; i < 20; ++i) {
        left = test ? said[1]*1e9 : free_memory(others);
        if (wanted <= left) return;
        if (!test) std::this_thread::sleep_for(std::chrono::milliseconds(150));
    }
    if (others > 5e9) fail("This model needs %.1f GB, and only about %.1f GB can be freed at the moment. Other programs hold %.1f GB for the graphics chip, perhaps another large model. Ending that one helps", wanted/1e9, left/1e9, others/1e9);
    fail("This model needs %.1f GB, and only about %.1f GB can be freed at the moment. Closing other programs helps", wanted/1e9, left/1e9);
}

id<MTLComputePipelineState> Engine::pipeline(std::string_view function, int rows) {
    thread_local std::string name;
    name = function;
    auto & known = made[rows];
    if (auto it = known.find(name); it != known.end()) return it->second;
    auto & c = coming[{name, rows}];
    if (!c) { c = std::make_shared<Coming>(); c->need = {name, rows}; ++late; seen.insert(c->need); if (getenv("CORE_LATE")) fprintf(stderr, "not prepared: %s, %d rows\n", name.c_str(), rows); }
    certain();
    make(*c);
    if (!c->state) fail("%s", c->error.c_str());
    return known[name] = c->state;
}

id<MTLBuffer> Engine::room(size_t bytes) {
    id<MTLBuffer> b = [chip.device newBufferWithLength:(bytes + 16383)/16384*16384 options:MTLResourceStorageModeShared | MTLResourceHazardTrackingModeUntracked];
    if (!b) fail("no memory for %.1f MB", bytes/1e6);
    return b;
}

void Engine::report(int checks) {
    double sum = 0;
    for (const auto & [name, t] : times) { printf("  %-32s%7.1f x %8.1f us = %8.2f ms\n", name.c_str(), double(t.second)/checks, t.first/t.second*1e6, t.first*1e3/checks); sum += t.first; }
    if (!times.empty()) printf("  together %.2f ms%s\n", sum*1e3/checks, trace ? ", every step alone" : "");
    times.clear();
}

void Encoder::step(const char * name, const char * function, std::initializer_list<Span> spans, MTLSize groups, MTLSize threads, const void * bytes, size_t size) { dispatch(name, function, spans, &groups, {}, threads, bytes, size); }
void Encoder::step(const char * name, const char * function, std::initializer_list<Span> spans, Span groups, MTLSize threads, const void * bytes, size_t size) { dispatch(name, function, spans, nullptr, groups, threads, bytes, size); }
void Encoder::dispatch(const char * name, const char * function, std::initializer_list<Span> spans, const MTLSize * groups, Span found, MTLSize threads, const void * bytes, size_t size) {
    if (engine->walking) return engine->note(function, (rows + round - 1)/round*round, threads.width*threads.height*threads.depth);
    id<MTLComputePipelineState> p = engine->pipeline(function, (rows + round - 1)/round*round);
    if (p.maxTotalThreadsPerThreadgroup < threads.width*threads.height*threads.depth) fail("%s: too many threads in a group", function);
    id<MTLCommandBuffer> alone = nil;
    auto to = enc;
    if (engine->trace) {
        alone = [engine->queue commandBuffer]; to = [alone computeCommandEncoder];
        if (!held.empty()) [to useResources:held.data() count:held.size() usage:MTLResourceUsageRead | MTLResourceUsageWrite];
    }
    if (!to) fail("%s: no encoder is open", name);
    [to setComputePipelineState:p];
    if (alone || !bound) [to setBuffer:check.buffer offset:check.at atIndex:0];
    bound = true;
    int i = 1;
    for (const auto & s : spans) { if (s.buffer) [to setBuffer:s.buffer offset:s.at atIndex:i]; ++i; }
    if (size) [to setBytes:bytes length:size atIndex:30];
    if (gate && !alone && gate->count >= gate->most && gate->whose.buffer) fail("a round's check has more than %d steps", gate->most);
    if (!groups) {
        if (gate) fail("%s: its number of groups comes from a step that may be left out", name);
        [to dispatchThreadgroupsWithIndirectBuffer:found.buffer indirectBufferOffset:found.at threadsPerThreadgroup:threads];
    } else if (gate && !alone && gate->count < gate->most) {
        if (gate->whose.buffer) ((uint32_t *) ((char *) gate->whose.buffer.contents + gate->whose.at))[gate->count] = uint32_t(guest + 1);
        const size_t at = size_t(gate->count++)*12;
        const uint32_t n[3] = {uint32_t(groups->width), uint32_t(groups->height), uint32_t(groups->depth)};
        memcpy((char *) gate->wanted.buffer.contents + gate->wanted.at + at, n, 12);
        [to dispatchThreadgroupsWithIndirectBuffer:gate->real.buffer indirectBufferOffset:gate->real.at + at threadsPerThreadgroup:threads];
    } else [to dispatchThreadgroups:*groups threadsPerThreadgroup:threads];
    ++steps;
    open = true;
    if (!alone) return;
    [to endEncoding]; [alone commit]; [alone waitUntilCompleted];
    if (alone.error) fail("%s: %s", name, alone.error.localizedDescription.UTF8String);
    auto & t = engine->times[name];
    t.first += alone.GPUEndTime - alone.GPUStartTime; ++t.second;
}

void Encoder::chat(int i) {
    guest = i;
    check = checks + size_t(i + 1)*sizeof(Check);
    rows = counts[i + 1];
    bound = false;
}

void Encoder::wait() {
    if (!open) return;
    open = false; ++waits;
    if (!engine->trace) [enc memoryBarrierWithScope:MTLBarrierScopeBuffers];
}

}  // namespace core
