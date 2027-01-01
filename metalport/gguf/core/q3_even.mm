// q3.even: Q4_K weights rounded to 8 levels at equal distances, 3.125 bits, for the matrix unit of an M5. These are NOT the file's numbers any more: only for Muse's draft, whose guesses are all checked.
// On draft's twelve texts it keeps 0.42% fewer guesses at any place (standard error 0.18) than with the file's 4 bits.
//   blocks    32 outputs x 256 inputs, 3,200 bytes, along the inputs first. Each: 32 x (scale, middle) as FP16, then 8 tiles (32 inputs each) x 32 lanes x 12 bytes.
//             weight = scale*(level - 3.5) + middle, level 0 to 7. The distance and the middle with the least squared error for the 256 weights of each output.
//   A lane has four words of eight levels, at the places where the unit of an M5 wants them in its registers. lanes_fit_even() asks the chip whether that is so.
//   Number 4*f + n of a lane (n: 0 to 3) is in word (f & 1)*2 + n/2, nibble f/2 + 4*(n & 1). It is input (f/4)*16 + (lane >> 3 & 1)*8 + (lane & 1)*4 + n of the tile and output (lane >> 1 & 3) + (lane >> 4)*4 + (f & 3)*8.
//   Three words are stored, a level in each nibble. The nibbles' top bits hold the fourth word, a bit of each level in each word.
// validation/gguf/core/t_core_even.mm opens every block again and checks that each weight got the nearest level.
#include "q3_even.h"
#include <arm_neon.h>
#include <cmath>
#include <cstring>

namespace core {
namespace {

constexpr size_t BLOCK = 144, EIGHT = 3200;
struct Head { __fp16 scale, minimum; uint8_t factors[12]; };

bool fits(const Tensor & t, const uint8_t * file) {
    if (t.type != "Q4_K" || t.ne[0] % 256 || t.ne[1]*t.ne[2] % 32) return false;
    for (size_t b = 0, n = size_t(t.ne[0]/256*t.ne[1]*t.ne[2]); b < n; ++b) {       // one scale and one minimum
        const uint8_t * f = file + b*BLOCK + 4; const int x = f[4] & 63;
        for (int i = 0; i < 4; ++i) if (f[i] != 1 || f[4 + i] != uint8_t(x | (x >> 4) << 6) || f[8 + i] != uint8_t(1 | (x & 15) << 4)) return false;
    }
    return true;
}

// All distances and middles that are tried, in units of a code: what each of the 16 codes becomes with them, and its squared error. A block's error is then a sum of 16 products.
constexpr int STEPS = 31, MIDDLES = 17, TRIES = STEPS*MIDDLES, ROOM = (TRIES + 15)/16*16;
double step_of(int c) { return (16 + c/MIDDLES)*.05; }
double middle_of(int c) { return 6.5 + c%MIDDLES*.125; }
struct Tries {
    float off[ROOM][16]; uint8_t level[TRIES][16];       // off: [16 tries together][code][try]
    Tries() {
        for (int c = 0; c < ROOM; ++c) for (int i = 0; i < 16; ++i) {
            const double l = std::min(7., std::max(0., std::floor((i - middle_of(c))/step_of(c) + 4))), d = middle_of(c) + step_of(c)*(l - 3.5) - i;
            off[c/16*16 + i][c%16] = c < TRIES ? float(d*d) : 1e9f;
            if (c < TRIES) level[c][i] = uint8_t(l);
        }
    }
    int best(const float * n) const {       // n: how many weights have each code. The first of the best
        float least = INFINITY; int at = 0;
        for (int c = 0; c < ROOM; c += 16) {
            float32x4_t s[4] = {};
            for (int i = 0; i < 16; ++i) for (int k = 0; k < 4; ++k) s[k] = vfmaq_n_f32(s[k], vld1q_f32(off[c + i] + 4*k), n[i]);
            const float here = vminvq_f32(vminq_f32(vminq_f32(s[0], s[1]), vminq_f32(s[2], s[3])));
            if (here < least) { least = here; float v[16]; for (int k = 0; k < 4; ++k) vst1q_f32(v + 4*k, s[k]); for (at = c; v[at - c] != here;) ++at; }
        }
        return at;
    }
};

void make(const Chip &, const Tensor & t, const uint8_t * file, uint8_t * to) {
    static const Tries tries; const Tries * T = &tries;
    const size_t along = size_t(t.ne[0]/256);
    dispatch_apply(size_t(t.ne[1]*t.ne[2]/32), DISPATCH_APPLY_AUTO, ^(size_t m) { for (size_t b = 0; b < along; ++b) {
        uint8_t * u = to + (m*along + b)*EIGHT;
        uint8x16_t level[32][16];
        for (size_t o = 0; o < 32; ++o) {
            const uint8_t * q = file + ((m*32 + o)*along + b)*BLOCK; Head h; memcpy(&h, q, sizeof h);
            uint8x16_t code[16];            // input by input
            for (int i = 0; i < 4; ++i) for (int k = 0; k < 2; ++k) { const uint8x16_t x = vld1q_u8(q + 16 + 32*i + 16*k); code[4*i + k] = vandq_u8(x, vdupq_n_u8(15)); code[4*i + 2 + k] = vshrq_n_u8(x, 4); }
            float n[16];
            for (int c = 0; c < 16; ++c) { uint8x16_t s = vdupq_n_u8(0); for (auto x : code) s = vsubq_u8(s, vceqq_u8(x, vdupq_n_u8(uint8_t(c)))); n[c] = vaddlvq_u8(s); }
            const int best = T->best(n);
            const __fp16 pair[2] = {__fp16(float(double(h.scale)*step_of(best))), __fp16(float(double(h.scale)*middle_of(best) - double(h.minimum)*(h.factors[4] & 63)))}; memcpy(u + 4*o, pair, 4);
            const uint8x16_t one = vld1q_u8(T->level[best]);
            for (int i = 0; i < 16; ++i) level[o][i] = vqtbl1q_u8(one, code[i]);
        }
        for (size_t tile = 0; tile < 8; ++tile) {
            uint32_t v[32][4];
            for (size_t o = 0; o < 16; ++o) {       // outputs o and o + 16 share their words
                const uint8x16_t low = vorrq_u8(level[o][2*tile], vshlq_n_u8(level[o + 16][2*tile], 4)), high = vorrq_u8(level[o][2*tile + 1], vshlq_n_u8(level[o + 16][2*tile + 1], 4));
                uint32_t w[8]; vst1q_u8((uint8_t *) w, vzip1q_u8(low, high)); vst1q_u8((uint8_t *) (w + 4), vzip2q_u8(low, high));
                for (size_t j = 0; j < 8; ++j) v[(j >> 1 & 1) | (o & 3) << 1 | (j >> 2) << 3 | (o >> 2 & 1) << 4][(o >> 3)*2 + (j & 1)] = w[j];
            }
            for (size_t l = 0; l < 32; ++l) { uint32_t three[3]; for (int w = 0; w < 3; ++w) three[w] = v[l][w] | (v[l][3] >> w & 0x11111111u) << 3; memcpy(u + 128 + (tile*32 + l)*12, three, 12); }
        }
    } });
}

const bool added = (orders().push_back({"q3.even", [](const Tensor & t) { return size_t(t.ne[0]/256*t.ne[1]*t.ne[2]/32)*EIGHT; }, make, nullptr, fits}), true);

}  // namespace

bool lanes_fit_even(const Chip & chip) {
    if (!chip.unit) return false;
    static const bool fit = [&] {
        NSString * text = @"#include <metal_stdlib>\n#include <metal_tensor>\n#include <MetalPerformancePrimitives/MetalPerformancePrimitives.h>\nusing namespace metal; using namespace mpp::tensor_ops;\n"
            "kernel void ask(device int * out [[buffer(0)]], ushort lane [[thread_index_in_simdgroup]], ushort lanes [[threads_per_simdgroup]]) {\n"
            "    matmul2d<matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroup> unit;\n"
            "    auto r = unit.get_right_input_cooperative_tensor<half, half, float>(); auto l = unit.get_left_input_cooperative_tensor<half, half, float>(); if (lanes != 32 || r.get_capacity() != 32 || l.get_capacity() != 16) return;\n"
            "    for (ushort i = 0; i < 32; ++i) { const auto at = r.get_multidimensional_index(i); out[lane*32 + i] = int(at[1])*32 + int(at[0]) + 1; }\n"
            "    for (ushort i = 0; i < 16; ++i) { const auto at = l.get_multidimensional_index(i); out[1024 + lane*16 + i] = int(at[1])*32 + int(at[0]) + 1; }\n}\n";
        id<MTLLibrary> library = [chip.device newLibraryWithSource:text options:[MTLCompileOptions new] error:nil];
        id<MTLFunction> function = [library newFunctionWithName:@"ask"];
        id<MTLComputePipelineState> pipeline = function ? [chip.device newComputePipelineStateWithFunction:function error:nil] : nil;
        id<MTLBuffer> out = [chip.device newBufferWithLength:8192 options:MTLResourceStorageModeShared];
        if (!pipeline || !out) return false;
        memset(out.contents, 0, 8192);
        id<MTLCommandBuffer> cb = [[chip.device newCommandQueue] commandBuffer];
        id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
        [e setComputePipelineState:pipeline]; [e setBuffer:out offset:0 atIndex:0];
        [e dispatchThreadgroups:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(32, 1, 1)]; [e endEncoding]; [cb commit]; [cb waitUntilCompleted];
        if (cb.error) return false;
        for (int o = 0; o < 32; ++o) for (int i = 0; i < 32; ++i) {
            const int lane = (i >> 2 & 1) | (o & 3) << 1 | (i >> 3 & 1) << 3 | (o >> 2 & 1) << 4;
            const int slot = ((o >> 3) + (i >> 4)*4)*4 + (i & 3);
            if (((const int *) out.contents)[lane*32 + slot] != o*32 + i + 1) return false;
            if (o < 16 && ((const int *) out.contents)[1024 + lane*16 + ((i >> 4)*2 + (o >> 3))*4 + (i & 3)] != o*32 + i + 1) return false;      // the text, row o
        }
        return true;
    }();
    return fit;
}

}  // namespace core
