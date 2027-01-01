#include "units.h"
#import <CoreML/CoreML.h>
#import <CoreVideo/CoreVideo.h>
#include <atomic>
#include <cmath>
#include <sys/sysctl.h>
#include <unistd.h>
#if defined(__aarch64__)
#include <arm_neon.h>
#endif

namespace core {

Shared Shared::make(id<MTLDevice> device, int lines, int values, bool bytes) {
    CVPixelBufferRef p = nullptr;
    NSDictionary * how = @{(id) kCVPixelBufferIOSurfacePropertiesKey: @{}, (id) kCVPixelBufferMetalCompatibilityKey: @YES};
    if (CVPixelBufferCreate(nullptr, size_t(values), size_t(lines), bytes ? kCVPixelFormatType_OneComponent8 : kCVPixelFormatType_OneComponent16Half, (__bridge CFDictionaryRef) how, &p)) return {};
    CVPixelBufferLockBaseAddress(p, 0);         // it stays locked, so its address doesn't change
    const size_t line = CVPixelBufferGetBytesPerRow(p), page = size_t(getpagesize());
    Shared s;
    if (line == size_t(values)*(bytes ? 1 : 2)) {
        s.span.buffer = [device newBufferWithBytesNoCopy:CVPixelBufferGetBaseAddress(p) length:(line*size_t(lines) + page - 1)/page*page options:MTLResourceStorageModeShared deallocator:nil];
        if (s.span.buffer) { s.base = CVPixelBufferGetBaseAddress(p); s.lines = lines; s.values = values; s.array = [[MLMultiArray alloc] initWithPixelBuffer:p shape:@[@(lines), @(values)]]; }
    }
    CVPixelBufferRelease(p);                    // the array holds it
    return s;
}

bool Neural::load(const std::string & folder) {
    if (@available(macOS 26, *)) {
        NSError * error = nil;
        NSURL * path = [NSURL fileURLWithPath:@(folder.c_str())];
        MLModelConfiguration * c = [MLModelConfiguration new];
        c.computeUnits = MLComputeUnitsCPUAndNeuralEngine;
        MLModel * m = [MLModel modelWithContentsOfURL:path configuration:c error:&error];
        if (!m) return false;
        dispatch_semaphore_t done = dispatch_semaphore_create(0);
        __block int here = 0, elsewhere = 0;
        [MLComputePlan loadContentsOfURL:path configuration:c completionHandler:^(MLComputePlan * plan, NSError *) {
            for (MLModelStructureProgramOperation * o in plan.modelStructure.program.functions[@"main"].block.operations)
                if (MLComputePlanDeviceUsage * u = [plan computeDeviceUsageForMLProgramOperation:o]) ++*([(id) u.preferredComputeDevice isKindOfClass:[MLNeuralEngineComputeDevice class]] ? &here : &elsewhere);
            dispatch_semaphore_signal(done);
        }];
        if (dispatch_semaphore_wait(done, dispatch_time(DISPATCH_TIME_NOW, 30*int64_t(NSEC_PER_SEC))) || elsewhere || !here) return false;
        NSArray<NSNumber *> * x = m.modelDescription.inputDescriptionsByName[@"x"].multiArrayConstraint.shape, * w = m.modelDescription.inputDescriptionsByName[@"w"].multiArrayConstraint.shape,
            * y = m.modelDescription.outputDescriptionsByName[@"y"].multiArrayConstraint.shape;
        if (x.count != 2 || w.count != 2 || y.count != 2) return false;
        N = x[0].intValue; K = x[1].intValue; whole = w[0].intValue; M = y[1].intValue;
        if (w[1].intValue != K || y[0].intValue != N || M <= 0 || M > whole) return false;
        model = m;
        return true;
    }
    return false;
}
bool Neural::run(const Shared & x, const Shared & w, const Shared & y) const {
    NSError * error = nil;
    MLDictionaryFeatureProvider * in = [[MLDictionaryFeatureProvider alloc] initWithDictionary:@{@"x": x.array, @"w": w.array} error:&error];
    MLPredictionOptions * to = [MLPredictionOptions new];
    to.outputBackings = @{@"y": y.array};
    id<MLFeatureProvider> r = in ? [model predictionFromFeatures:in options:to error:&error] : nil;
    return r && [r featureValueForName:@"y"].multiArrayValue.pixelBuffer == y.array.pixelBuffer;
}

static void each(int count, void (^job)(int)) {        // one matrix unit serves a cluster of cores, so more threads than four add little
    std::atomic<int> counter{0}, * next = &counter;
    dispatch_apply(4, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t) { for (int i; (i = (*next)++) < count;) job(i); });
}

// A row has only 16 different weights for 256 inputs, so a table gives them. Rounded as in q4_rows32.metalh.
void rows32_int8(const uint8_t * from, int K, int first, int rows, const float * scales, int8_t * to) {
    const size_t blocks = size_t(K)/256;
    each(rows/32, ^(int part) {
        const size_t m = size_t(first/32 + part);
        for (size_t r = 0; r < 32; ++r) {
            int8_t * out = to + (size_t(part)*32 + r)*size_t(K);
            const float to_codes = 256/scales[m*32 + r];
            for (size_t b = 0; b < blocks; ++b, out += 256) {
                const uint8_t * place = from + (m*blocks + b)*4224;
                const auto * pair = (const __fp16 *) (place + 4096) + 2*r;
                const float scale = pair[0], minimum = 7.5f*scale - float(pair[1]);
                const auto a = uint16_t(std::rint(scale*to_codes)), z = uint16_t(std::rint(128*256 + 128 - minimum*to_codes));
                int8_t table[16];
                for (int q = 0; q < 16; ++q) table[q] = int8_t((uint16_t(q*a + z) >> 8) ^ 128);
#if defined(__aarch64__)
                const int8x16_t t = vld1q_s8(table);
                for (size_t g = 0; g < 4; ++g) for (size_t h = 0; h < 2; ++h) {
                    const uint8x16_t two = vld1q_u8(place + g*1024 + r*32 + h*16);
                    vst1q_s8(out + g*64 + h*16, vqtbl1q_s8(t, vandq_u8(two, vdupq_n_u8(15))));
                    vst1q_s8(out + g*64 + h*16 + 32, vqtbl1q_s8(t, vshrq_n_u8(two, 4)));
                }
#else
                for (size_t i = 0; i < 256; ++i) { const uint8_t two = place[i/64*1024 + r*32 + i%32]; out[i] = table[i%64 < 32 ? two & 15 : two >> 4]; }
#endif
            }
        }
    });
}

void plain_product(int K, int M, int N, const int8_t * x, const int8_t * w, __fp16 * y) {
    dispatch_apply(size_t(M), dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t m) {
        for (int n = 0; n < N; ++n) {
            const int8_t * a = x + size_t(n)*size_t(K), * b = w + m*size_t(K);
            int sum = 0;
            for (int k = 0; k < K; ++k) sum += a[k]*b[k];
            y[size_t(n)*size_t(M) + m] = __fp16(float(sum)/32768);
        }
    });
}

}  // namespace core

#if defined(__aarch64__)
#include <arm_sme.h>
#define SME __attribute__((target("sme")))
namespace core {
SME static uint64_t vector_bytes() { return svcntsb(); }
bool cores_ready() {
    static const bool ready = [] {
        for (const char * what : {"hw.optional.arm.FEAT_SME", "hw.optional.arm.SME_I8I32"}) { int has = 0; size_t size = sizeof has; if (sysctlbyname(what, &has, &size, nullptr, 0) || !has) return false; }
        return vector_bytes() == 64;
    }();
    return ready;
}
// 16 lines of K bytes: every vector holds four neighbours of each line.
__arm_new("za") __arm_locally_streaming SME static void pack(const int8_t * from, int K, int8_t * to) {
    const svbool_t all = svptrue_b32();
    for (int k = 0; k < K; k += 64) {
        for (uint32_t r = 0; r < 16; ++r) svld1_hor_za32(0, r, all, (const int32_t *) (from + size_t(r)*size_t(K) + k));
        for (uint32_t c = 0; c < 16; ++c) svst1_ver_za32(0, c, all, (int32_t *) (to + size_t(k)*16 + c*64));
    }
}
// 32 tokens x 32 rows, or the first 16 tokens in half the time.
template<bool BOTH> __arm_new("za") __arm_locally_streaming SME static void square(const int8_t * x, const int8_t * w, int K, __fp16 * y, size_t pitch) {
    const svbool_t all = svptrue_b8(), words = svptrue_b32();
    const size_t half = size_t(K)*16;
    svzero_za();
    for (size_t k = 0; k < half; k += 64) {
        const svint8_t x0 = svld1_s8(all, x + k), w0 = svld1_s8(all, w + k), w1 = svld1_s8(all, w + half + k);
        svmopa_za32_s8_m(0, all, all, x0, w0);
        svmopa_za32_s8_m(1, all, all, x0, w1);
        if constexpr (BOTH) {
            const svint8_t x1 = svld1_s8(all, x + half + k);
            svmopa_za32_s8_m(2, all, all, x1, w0);
            svmopa_za32_s8_m(3, all, all, x1, w1);
        }
    }
    const svint32_t zero = svdup_n_s32(0);
#define PUT(tile, to) svst1h_u32(words, (uint16_t *) (to), svreinterpret_u32_f16(svcvt_f16_f32_x(words, svmul_n_f32_x(words, svcvt_f32_s32_x(words, svread_hor_za32_s32_m(zero, words, tile, r)), 1.f/32768))))
    for (uint32_t r = 0; r < 16; ++r) {
        PUT(0, y + r*pitch);
        PUT(1, y + r*pitch + 16);
        if constexpr (BOTH) { PUT(2, y + (16 + r)*pitch); PUT(3, y + (16 + r)*pitch + 16); }
    }
#undef PUT
}
void cores_pack(int K, int lines, const int8_t * from, int8_t * to) { each(lines/16, ^(int i) { const size_t at = size_t(i)*16*size_t(K); pack(from + at, K, to + at); }); }
void cores_product(int K, int M, int N, const int8_t * x, const int8_t * w, __fp16 * y) {
    // A chip has one or two matrix units for these threads. Whole strips of 32 tokens go in pairs. What is left behind the last pair would keep one unit waiting for the other, so that is divided
    // by rows as well. Dividing everything by rows took longer where there is nothing left: 190 tokens of Muse 667 ms instead of 640 (M4 Max)
    const auto part = [=](int n, int first, int last) {
        const int8_t * tokens = x + size_t(n)*size_t(K);
        for (int m = first; m < last; m += 32) {
            const int8_t * rows = w + size_t(m)*size_t(K);
            __fp16 * to = y + size_t(n)*size_t(M) + m;
            if (N - n > 16) square<true>(tokens, rows, K, to, size_t(M)); else square<false>(tokens, rows, K, to, size_t(M));
        }
    };
    const int whole = N/64*2, left = (N - whole*32 + 31)/32, band = (M/4 + 31)/32*32, bands = (M + band - 1)/band;
    each(whole + left*bands, ^(int i) {
        if (i < whole) return part(i*32, 0, M);
        const int first = (i - whole)/left*band;
        part((whole + (i - whole)%left)*32, first, std::min(M, first + band));
    });
}
}  // namespace core
#else
namespace core {
bool cores_ready() { return false; }
void cores_pack(int, int, const int8_t *, int8_t *) {}
void cores_product(int, int, int, const int8_t *, const int8_t *, __fp16 *) {}
}
#endif
