"""The processor's own matrix unit (SME, from the M4 on) as a third worker for long Muse prompts, beside the GPU and the Neural Engine.

build_t_muse_halves gives rows of a feed-forward product to the Neural Engine as INT8 x INT8. This module adds the same whole sums on the
processor cores, for further rows of the same product. Tokens and weights are the bytes that the GPU has prepared for the Neural Engine, the
sums are exact 32-bit integers, stored as half times 2^-15, and the GPU scales and adds them as it does with the other rows. So there is no
new kind of rounding. Measured on an M4 Max: 3.5 T products/s with three threads, also while the GPU (5.8) and the Neural Engine (7.3) work.
Chips without the unit (M1 to M3) answer 0 to mp_cores_ready() and keep their old split.
"""
DECLARE = """bool mp_cores_ready(void);         // is there a matrix unit with vectors of 64 bytes?
"""
CODE = r"""
// INT8 x INT8 on the matrix unit of the processor cores. Written for vectors of 64 bytes, tokens and rows in blocks of 32.
#if defined(__aarch64__)
#include <arm_sme.h>
#include <sys/sysctl.h>
#define MP_CORES __attribute__((target("sme")))
MP_CORES static uint64_t mp_cores_vector(void) { return svcntsb(); }
bool mp_cores_ready(void) {
    static bool ready;
    static dispatch_once_t once;
    dispatch_once(&once, ^{
        int all = 1;
        for (int i = 0; i < 2; ++i) {
            int has = 0; size_t size = sizeof(has);
            if (sysctlbyname(i ? "hw.optional.arm.SME_I8I32" : "hw.optional.arm.FEAT_SME", &has, &size, NULL, 0) || !has) all = 0;
        }
        ready = all && mp_cores_vector() == 64;
    });
    return ready;
}
// 16 lines of K bytes, as K/4 vectors that hold four neighbours of every line.
MP_CORES __arm_new("za") __arm_locally_streaming static void mp_cores_pack(const int8_t * from, int K, int8_t * to) {
    const svbool_t all = svptrue_b32();
    for (int k = 0; k < K; k += 64) {
        for (uint32_t r = 0; r < 16; ++r) svld1_hor_za32(0, r, all, (const int32_t *) (from + (size_t) r*K + k));
        for (uint32_t c = 0; c < 16; ++c) svst1_ver_za32(0, c, all, (int32_t *) (to + (size_t) k*16 + c*64));
    }
}
// 32 tokens x 32 rows.
MP_CORES __arm_new("za") __arm_locally_streaming static void mp_cores_tile(const int8_t * x, const int8_t * w, int K, __fp16 * y, size_t pitch) {
    const svbool_t all = svptrue_b8(), words = svptrue_b32();
    const size_t half = (size_t) K*16;
    svzero_za();
    for (size_t k = 0; k < half; k += 64) {
        const svint8_t x0 = svld1_s8(all, x + k), x1 = svld1_s8(all, x + half + k), w0 = svld1_s8(all, w + k), w1 = svld1_s8(all, w + half + k);
        svmopa_za32_s8_m(0, all, all, x0, w0);
        svmopa_za32_s8_m(1, all, all, x0, w1);
        svmopa_za32_s8_m(2, all, all, x1, w0);
        svmopa_za32_s8_m(3, all, all, x1, w1);
    }
    const svint32_t zero = svdup_n_s32(0);
#define MP_CORES_PUT(tile, to) svst1h_u32(words, (uint16_t *) (to), svreinterpret_u32_f16(svcvt_f16_f32_x(words, svmul_n_f32_x(words, svcvt_f32_s32_x(words, svread_hor_za32_s32_m(zero, words, tile, r)), 1.f/32768))))
    for (uint32_t r = 0; r < 16; ++r) {
        MP_CORES_PUT(0, y + r*pitch);
        MP_CORES_PUT(1, y + r*pitch + 16);
        MP_CORES_PUT(2, y + (16 + r)*pitch);
        MP_CORES_PUT(3, y + (16 + r)*pitch + 16);
    }
#undef MP_CORES_PUT
}
static void mp_cores_each(int count, void (^job)(int)) {      // one matrix unit serves a cluster of cores, so more threads add little
    __block atomic_int next = 0;
    atomic_int * at = &next;
    dispatch_apply(4, dispatch_get_global_queue(QOS_CLASS_USER_INTERACTIVE, 0), ^(size_t t) { (void) t; for (int i; (i = atomic_fetch_add(at, 1)) < count;) job(i); });
}
// N tokens x M rows. xs and ws keep the packed bytes, fresh says which of them to pack again (1: tokens, 2: rows).
static void mp_cores_run(int K, int M, int N, const int8_t * x, const int8_t * w, int8_t * xs, int8_t * ws, int fresh, __fp16 * y) {
    const int first = fresh & 1 ? N/16 : 0, rows = fresh & 2 ? M/16 : 0;
    mp_cores_each(first + rows, ^(int i) {
        const size_t at = (size_t) (i < first ? i : i - first)*16*K;
        if (i < first) mp_cores_pack(x + at, K, xs + at); else mp_cores_pack(w + at, K, ws + at);
    });
    mp_cores_each(N/32, ^(int n) { for (int m = 0; m < M; m += 32) mp_cores_tile(xs + (size_t) n*32*K, ws + (size_t) m*K, K, y + (size_t) n*32*M + m, M); });
}
#else
bool mp_cores_ready(void) { return false; }
static void mp_cores_run(int K, int M, int N, const int8_t * x, const int8_t * w, int8_t * xs, int8_t * ws, int fresh, __fp16 * y) { (void) K; (void) M; (void) N; (void) x; (void) w; (void) xs; (void) ws; (void) fresh; (void) y; }
#endif
"""


def fill(text, **values):
    for name, value in values.items():
        text = text.replace(f"@{name}@", str(value))
    return text
