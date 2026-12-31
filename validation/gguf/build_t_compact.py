"""compact: Q4_K weights without the repeated scales, on Macs without a GPU matrix unit. NOT bit-exact, fast mode only.

A Q4_K block has 256 codes of 4 bits, 16 scales and minimums of 6 bits and two FP16 factors: 144 bytes. In some files, such as the published
Muse file, all groups of a block have the same scale and minimum. One FP16 pair for a block then says the same in 132 bytes, 8.3% less to read.
The products of drafted tokens wait for the memory, so they get faster. The order of a matrix: for each row the codes of all its blocks as they
were, then half2(scale, minimum) for each block. The scale of Muse's blocks is exact in FP16. The minimum is rounded by at most 2^-11 of itself.

The weights get this order while they are loaded, in a buffer type of their own, "compact". The worker asks mp_compact_names() for the matrices
of a file and tells llama.cpp to place them there. It then reads the file without the file cache instead of mapping it. A mapped file would stay
in memory beside the new weights. mp_compact_names() reads a few blocks of each matrix, and the load itself checks every block: a matrix that does not fit is kept in the usual order.
Kernels here read the new order: few_rows (2 to 16 tokens), one row, short prompts and long prompts. build_t_muse_halves has those for the
Neural Engine. ggml_metal_buffer_get_id() returns a copy in the usual order for all other code, made when it is first needed. So code that
does not know about this stays right and only costs memory. MP_COMPACT_TRACE=1 prints these copies.
Only with MP_M2_UNIT=1, like t_m4_checks. MP_M2_NO=COMPACT turns it off.
"""
from . import build_t_m4_checks as checks
from .build_moe import replace_once
from .build_prefill import HOST
from .build_prefill_v2 import MATMUL

BACKEND, DEVICE, DEVICE_H, DEVICE_M = "ggml-metal.cpp", "ggml-metal-device.cpp", "ggml-metal-device.h", "ggml-metal-device.m"
FEW, ONE, SHORT, UNPACK = "kernels/mul_mv_mma.metal", "kernels/mul_mv.metal", "kernels/mul_mm.metal", "kernels/dequantize.h"

DECLARE = """
// Weights in the compact order of Q4_K, see build_t_compact.
#ifdef __cplusplus
extern "C" {
#endif
bool mp_compact_is(const struct ggml_tensor * t);                                 // a tensor, or a view of one, in the compact buffer type
bool mp_compact_fits(const struct ggml_tensor * op);                              // a product whose weights are compact, of a kind with kernels for them
struct ggml_metal_buffer_id mp_compact_place(const struct ggml_tensor * t);       // where its compact weights are
struct ggml_metal_buffer_id mp_compact_plain(const struct ggml_tensor * t);       // where a copy in the usual order is
struct ggml_metal_buffer_id mp_buffer_place(ggml_metal_buffer_t buf, const void * data);
bool mp_compact_checks(ggml_metal_library_t lib, const struct ggml_tensor * op);  // few rows with the kernels for compact weights
#ifdef __cplusplus
}
#endif
"""
GET_ID = "struct ggml_metal_buffer_id ggml_metal_buffer_get_id(ggml_metal_buffer_t buf, const struct ggml_tensor * t) {\n    struct ggml_metal_buffer_id res = { nil, 0 };\n"
PLACE = """struct ggml_metal_buffer_id mp_buffer_place(ggml_metal_buffer_t buf, const void * data) {
    struct ggml_metal_buffer_id res = { nil, 0 };
    for (int i = 0; i < buf->n_buffers; ++i) {
        const int64_t at = (int64_t) data - (int64_t) buf->buffers[i].data;
        if (at >= 0 && at < (int64_t) buf->buffers[i].size) {
            res.metal = buf->buffers[i].metal;
            res.offs = (size_t) at;
            break;
        }
    }
    return res;
}

"""

TYPE = r"""
// Q4_K weights whose groups share scale and minimum, in 132 instead of 144 bytes for a block. See build_t_compact.
#include <algorithm>
#include <atomic>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <dispatch/dispatch.h>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include "gguf.h"

namespace {
constexpr size_t mp_block = 144, mp_small = 132;
struct mp_compact_entry { size_t bytes; bool packed; ggml_metal_buffer_t plain; };
std::mutex mp_compact_mutex;
std::map<const void *, mp_compact_entry> mp_compact_all;        // by the address of the weights

const ggml_tensor * mp_compact_root(const ggml_tensor * t) { return t->view_src ? t->view_src : t; }
bool mp_compact_shape(const ggml_tensor * t) {
    return t->type == GGML_TYPE_Q4_K && t->op == GGML_OP_NONE && !t->view_src && t->ne[0] % 256 == 0 && t->ne[2] == 1 && t->ne[3] == 1 &&
        ggml_type_size(GGML_TYPE_Q4_K) == mp_block;
}
// One scale and one minimum for all groups, and both as FP16. False if that changes a weight by more than 1/64 of a step.
bool mp_compact_block(const uint8_t * block, __fp16 * to) {
    __fp16 d[2];
    std::memcpy(d, block, 4);
    const uint8_t * s = block + 4;
    const int scale = s[0] & 63, low = s[4] & 63;
    for (int j = 0; j < 4; ++j) {
        if ((s[j] & 63) != scale || (s[4 + j] & 63) != low || ((s[8 + j] & 15) | (s[j] >> 6 << 4)) != scale || ((s[8 + j] >> 4) | (s[4 + j] >> 6 << 4)) != low) return false;
    }
    const float x = float(d[0])*scale, y = float(d[1])*low;
    to[0] = __fp16(x);
    to[1] = __fp16(y);
    return std::isfinite(float(to[0])) && std::isfinite(float(to[1])) && 15*std::fabs(float(to[0]) - x) + std::fabs(float(to[1]) - y) <= std::fabs(x)/64;
}
bool mp_compact_pack(const ggml_tensor * t, const uint8_t * from, uint8_t * to) {
    const size_t blocks = t->ne[0]/256, rows = t->ne[1], part = 64;
    std::atomic<bool> good{true};
    auto * ok = &good;
    dispatch_apply((rows + part - 1)/part, dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t p) {
        for (size_t r = p*part; r < std::min(rows, (p + 1)*part) && *ok; ++r) {
            const uint8_t * a = from + r*blocks*mp_block;
            uint8_t * b = to + r*blocks*mp_small;
            for (size_t i = 0; i < blocks; ++i) {
                if (!mp_compact_block(a + i*mp_block, (__fp16 *) (b + blocks*128 + 4*i))) { *ok = false; return; }
                std::memcpy(b + i*128, a + i*mp_block + 16, 128);
            }
        }
    });
    return good;
}
void mp_compact_unpack(const ggml_tensor * t, const uint8_t * from, uint8_t * to) {
    const size_t blocks = t->ne[0]/256;
    dispatch_apply(t->ne[1], dispatch_get_global_queue(QOS_CLASS_USER_INITIATED, 0), ^(size_t r) {
        const uint8_t * a = from + r*blocks*mp_small;
        uint8_t * b = to + r*blocks*mp_block;
        for (size_t i = 0; i < blocks; ++i, b += mp_block) {
            std::memcpy(b, a + blocks*128 + 4*i, 4);
            std::memset(b + 4, 1, 8);                       // all scales and minimums are 1
            std::memset(b + 12, 0x11, 4);
            std::memcpy(b + 16, a + i*128, 128);
        }
    });
}
}

static const char * mp_compact_get_name(ggml_backend_buffer_type_t) { return "MTL_Compact"; }
static size_t mp_compact_get_alloc_size(ggml_backend_buffer_type_t, const ggml_tensor * t) {
    return mp_compact_shape(t) ? ggml_nbytes(t)/mp_block*mp_small : ggml_nbytes(t);
}
static ggml_metal_buffer_t mp_compact_copy(ggml_backend_buffer_t buffer, size_t bytes) {
    auto * copy = ggml_metal_buffer_init((ggml_metal_device_t) buffer->buft->device->context, bytes, true);
    GGML_ASSERT(copy && ggml_metal_buffer_is_shared(copy) && "no memory for weights in their usual order");
    return copy;
}
static void mp_compact_set_tensor(ggml_backend_buffer_t buffer, ggml_tensor * t, const void * data, size_t offset, size_t size) {
    const auto * root = mp_compact_root(t);
    if (!mp_compact_shape(root)) { std::memcpy((char *) t->data + offset, data, size); return; }
    std::lock_guard<std::mutex> lock(mp_compact_mutex);
    auto & e = mp_compact_all[root->data];
    const size_t bytes = ggml_nbytes(root);
    offset += (const char *) t->data - (const char *) root->data;
    if (!e.plain && offset == 0 && size == bytes && mp_compact_pack(root, (const uint8_t *) data, (uint8_t *) root->data)) {
        e = { bytes, true, nullptr };
        return;
    }
    if (!e.plain) {
        auto * plain = mp_compact_copy(buffer, bytes);
        if (e.packed) mp_compact_unpack(root, (const uint8_t *) root->data, (uint8_t *) ggml_metal_buffer_get_base(plain));
        e.plain = plain;
        if (std::getenv("MP_COMPACT_TRACE")) std::fprintf(stderr, "MP_COMPACT kept %s\n", root->name);
    }
    e.bytes = bytes;
    e.packed = false;
    std::memcpy((char *) ggml_metal_buffer_get_base(e.plain) + offset, data, size);
}
static void * mp_compact_whole(const ggml_tensor * root) {      // with the lock held
    auto & e = mp_compact_all[root->data];
    if (!e.plain) {
        GGML_ASSERT(e.packed && "weights are read before they are loaded");
        e.plain = mp_compact_copy(root->buffer, e.bytes);
        mp_compact_unpack(root, (const uint8_t *) root->data, (uint8_t *) ggml_metal_buffer_get_base(e.plain));
        if (std::getenv("MP_COMPACT_TRACE")) std::fprintf(stderr, "MP_COMPACT copied %s\n", root->name);
    }
    return ggml_metal_buffer_get_base(e.plain);
}
static void mp_compact_get_tensor(ggml_backend_buffer_t, const ggml_tensor * t, void * data, size_t offset, size_t size) {
    const auto * root = mp_compact_root(t);
    if (!mp_compact_shape(root)) { std::memcpy(data, (const char *) t->data + offset, size); return; }
    std::lock_guard<std::mutex> lock(mp_compact_mutex);
    std::memcpy(data, (const char *) mp_compact_whole(root) + ((const char *) t->data - (const char *) root->data) + offset, size);
}
static void mp_compact_free_buffer(ggml_backend_buffer_t buffer) {
    {
        std::lock_guard<std::mutex> lock(mp_compact_mutex);
        const char * base = (const char *) ggml_metal_buffer_get_base((ggml_metal_buffer_t) buffer->context);
        for (auto it = mp_compact_all.lower_bound(base); it != mp_compact_all.end() && (const char *) it->first < base + buffer->size; it = mp_compact_all.erase(it)) {
            if (it->second.plain) ggml_metal_buffer_free(it->second.plain);
        }
    }
    ggml_backend_metal_buffer_shared_free_buffer(buffer);
}
static ggml_backend_buffer_t mp_compact_alloc_buffer(ggml_backend_buffer_type_t buft, size_t size) {
    auto * res = ggml_metal_buffer_init((ggml_metal_device_t) buft->device->context, size, true);
    if (!res) return nullptr;
    GGML_ASSERT(ggml_metal_buffer_is_shared(res));
    ggml_backend_buffer_i calls = {};
    calls.free_buffer = mp_compact_free_buffer;
    calls.get_base = ggml_backend_metal_buffer_shared_get_base;
    calls.set_tensor = mp_compact_set_tensor;
    calls.get_tensor = mp_compact_get_tensor;
    calls.clear = ggml_backend_metal_buffer_shared_clear;
    return ggml_backend_buffer_init(buft, calls, res, size);
}

extern "C" bool mp_compact_is(const ggml_tensor * t) {
    const auto * root = mp_compact_root(t);
    return root->buffer && root->buffer->iface.set_tensor == mp_compact_set_tensor && mp_compact_shape(root);
}
extern "C" bool mp_compact_fits(const ggml_tensor * op) {
    const auto * w = op->src[0], * x = op->src[1];
    if (op->op != GGML_OP_MUL_MAT || !w || !x || w->view_src || !mp_compact_is(w) || x->type != GGML_TYPE_F32 || op->type != GGML_TYPE_F32 ||
        x->ne[2] != 1 || x->ne[3] != 1 || ggml_prec_get_src(op, 1) != GGML_PREC_UNDEFINED) return false;
    std::lock_guard<std::mutex> lock(mp_compact_mutex);
    const auto it = mp_compact_all.find(w->data);
    return it != mp_compact_all.end() && it->second.packed;
}
extern "C" ggml_metal_buffer_id mp_compact_place(const ggml_tensor * t) { return mp_buffer_place((ggml_metal_buffer_t) t->buffer->context, t->data); }
extern "C" ggml_metal_buffer_id mp_compact_plain(const ggml_tensor * t) {
    const auto * root = mp_compact_root(t);
    std::lock_guard<std::mutex> lock(mp_compact_mutex);
    auto at = mp_buffer_place((mp_compact_whole(root), mp_compact_all[root->data].plain), ggml_metal_buffer_get_base(mp_compact_all[root->data].plain));
    at.offs += (const char *) t->data - (const char *) root->data;
    return at;
}
// The buffer type, or nullptr where its kernels are not used.
extern "C" __attribute__((visibility("default"))) ggml_backend_buffer_type_t mp_compact_type(void) {
    static ggml_backend_buffer_type type = {
        { mp_compact_get_name, mp_compact_alloc_buffer, nullptr, ggml_backend_metal_buffer_type_shared_get_alignment, ggml_backend_metal_buffer_type_shared_get_max_size,
          mp_compact_get_alloc_size, nullptr, ggml_backend_metal_buffer_type_shared_is_host },
        ggml_backend_reg_dev_get(ggml_backend_metal_reg(), 0), nullptr };
    if (!type.device) return nullptr;
    const auto * props = ggml_metal_device_get_props((ggml_metal_device_t) type.device->context);
    const char * unit = std::getenv("MP_M2_UNIT"), * off = std::getenv("MP_M2_NO");
    const bool on = !props->has_tensor && props->has_simdgroup_mm && props->use_shared_buffers && unit && !std::strcmp(unit, "1") &&
        !(off && (std::strstr(off, "COMPACT") || std::strstr(off, "CHECKS")));
    return on ? &type : nullptr;
}
// The matrices of a file that can have the compact order, as one pattern for llama.cpp's placement, or nullptr. Valid until the next call.
// Names that differ in their numbers belong together: all of them or none.
extern "C" __attribute__((visibility("default"))) const char * mp_compact_names(const char * path) {
    static std::string text;
    text.clear();
    if (!path || !mp_compact_type()) return nullptr;
    std::unique_ptr<gguf_context, decltype(&gguf_free)> file(gguf_init_from_file(path, { true, nullptr }), gguf_free);
    std::unique_ptr<FILE, int (*)(FILE *)> raw(std::fopen(path, "rb"), std::fclose);
    if (!file || !raw) return nullptr;
    std::map<std::string, bool> kinds;
    for (int64_t i = 0; i < gguf_get_n_tensors(file.get()); ++i) {
        const std::string name = gguf_get_tensor_name(file.get(), i), end = ".weight";
        if (gguf_get_tensor_type(file.get(), i) != GGML_TYPE_Q4_K || name.size() <= end.size() || name.compare(name.size() - end.size(), end.size(), end) ||
            name.compare(0, 10, "token_embd") == 0) continue;
        std::string kind;
        for (size_t k = 0; k < name.size(); ++k) {
            if (std::isdigit((unsigned char) name[k])) { if (!k || !std::isdigit((unsigned char) name[k - 1])) kind += "[0-9]+"; }
            else { if (!std::isalnum((unsigned char) name[k]) && name[k] != '_') kind += '\\'; kind += name[k]; }
        }
        const size_t blocks = gguf_get_tensor_size(file.get(), i)/mp_block, from = gguf_get_data_offset(file.get()) + gguf_get_tensor_offset(file.get(), i);
        bool good = blocks > 0;
        for (size_t j = 0; j < 16 && good; ++j) {
            uint8_t block[16];
            __fp16 pair[2];
            good = !fseeko(raw.get(), off_t(from + blocks*j/16*mp_block), SEEK_SET) && std::fread(block, sizeof(block), 1, raw.get()) == 1 && mp_compact_block(block, pair);
        }
        const auto it = kinds.emplace(kind, true).first;
        it->second = it->second && good;
    }
    for (const auto & [kind, good] : kinds) if (good) text += (text.empty() ? "^(" : "|") + kind;
    if (text.empty()) return nullptr;
    text += ")$";
    return text.c_str();
}
"""

HELPER = r"""
// 16 weights of a row in the compact order of build_t_compact, from column k on. Same values as dequantize_q4_K for these scales.
static inline void mp_compact_16(device const uchar * row, int blocks, int k, thread half4x4 & to) {
    const short g = k/16%16;
    device const uchar * q = row + k/256*128 + g/4*32 + (g & 1)*16;
    const float2 scale = float2(((device const half2 *) (row + blocks*128))[k/256]);
    const float step = g & 2 ? scale.x/16 : scale.x;
    const ushort mask = g & 2 ? 0xF0 : 0x0F;
    FOR_UNROLL (short i = 0; i < 16; ++i) to[i/4][i%4] = half(step*(q[i] & mask) - scale.y);
}
"""

# few rows: the kernel of t_m4_checks with other addresses
ROWS = [("kernel void kernel_mp_rows_q4_K(", "kernel void kernel_mp_rows_compact("),
        ("    device const block_q4_K * w[NT];\n    FOR_UNROLL (short t = 0; t < NT; ++t) w[t] = (device const block_q4_K *) mul_mv_mma_src0_row(tile, args, src0, t);\n",
         "    const int blocks = args.ne00/256;\n    device const uchar * w[NT];\n"
         "    FOR_UNROLL (short t = 0; t < NT; ++t) w[t] = (device const uchar *) src0 + (ulong) min(tile.i01 + 8*t + tile.fm, args.ne01 - 1)*(blocks*132);\n"),
        ("*(device const ushort4 *)(w[t][at/4].qs + 32*(at%4) + 4*tile.fn)", "*(device const ushort4 *)(w[t] + 32*at + 4*tile.fn)"),
        ("            device const block_q4_K & from = w[t][g*SPAN/4];\n            const float2 scale = float2(from.d, from.dmin)*float2(from.scales[0] & 63, from.scales[4] & 63);\n",
         "            const float2 scale = float2(((device const half2 *) (w[t] + blocks*128))[g*SPAN/4]);\n")]
ROWS_NAME = "kernel_mp_rows_compact_nt%d_rt%d"

# one row: stock's kernel with one scale for a block
ONE_FROM = "template<int nr0, typename args_t>\nvoid kernel_mul_mv_q4_K_f32_impl("
ONE_ROW = [("void kernel_mul_mv_q4_K_f32_impl(", "void kernel_mp_compact_mv_impl("),
           ("    constexpr uint16_t kmask1 = 0x3f3f;\n    constexpr uint16_t kmask2 = 0x0f0f;\n    constexpr uint16_t kmask3 = 0xc0c0;\n", ""),
           ("    const uint64_t offset0 = first_row*args.nb01 + (i12/FC_mul_mv_r2)*args.nb02 + (i13/FC_mul_mv_r3)*args.nb03;\n", "    const int wide = nb*132;\n"),
           ("    device const block_q4_K * x = (device const block_q4_K *) (src0 + offset0);\n", "    device const uchar * x = (device const uchar *) src0 + (ulong) first_row*wide;\n"),
           ("    uint16_t sc16[4];\n    thread const uint8_t * sc8 = (thread const uint8_t *)sc16;\n", ""),
           ("        device const uint16_t * sc = (device const uint16_t *)x[ib].scales + iq;\n", ""),
           ("(device const uint16_t *)x[ib].qs + 16 * iq + 4 * ir;", "(device const uint16_t *)(x + ib*128) + 16 * iq + 4 * ir;"),
           ("        device const half     * dh = &x[ib].d;\n", "        device const half2    * dh = (device const half2 *)(x + nb*128) + ib;\n"),
           ("""            sc16[0] = sc[0] & kmask1;
            sc16[1] = sc[2] & kmask1;
            sc16[2] = ((sc[4] >> 0) & kmask2) | ((sc[0] & kmask3) >> 2);
            sc16[3] = ((sc[4] >> 4) & kmask2) | ((sc[2] & kmask3) >> 2);

""", ""),
           ("""            sumf[row] += dh[0] * ((acc1[0] + 1.f/256.f * acc1[1]) * sc8[0] +
                                  (acc1[2] + 1.f/256.f * acc1[3]) * sc8[1] * 1.f/16.f +
                                  (acc2[0] + 1.f/256.f * acc2[1]) * sc8[4] +
                                  (acc2[2] + 1.f/256.f * acc2[3]) * sc8[5] * 1.f/16.f) -
                         dh[1] * (sumy[0] * sc8[2] + sumy[1] * sc8[3] + sumy[2] * sc8[6] + sumy[3] * sc8[7]);
""", """            const float4 acc = acc1 + acc2;
            const float2 scale = float2(dh[0]);
            sumf[row] += scale.x*(acc[0] + acc[1]/256 + (acc[2] + acc[3]/256)/16) - scale.y*(sumy[0] + sumy[1] + sumy[2] + sumy[3]);
"""),
           ("            q1 += args.nb01/2;\n            sc += args.nb01/2;\n            dh += args.nb01/2;\n", "            q1 += wide/2;\n            dh += wide/4;\n")]
ONE_NAMED = """
[[host_name("kernel_mp_compact_mv")]]
kernel void kernel_mp_compact_mv(constant ggml_metal_kargs_mul_mv & args, device const char * src0, device const char * src1, device char * dst,
        uint3 tgpig [[threadgroup_position_in_grid]], ushort tiisg [[thread_index_in_simdgroup]], ushort sgitg [[simdgroup_index_in_threadgroup]]) {
    kernel_mp_compact_mv_impl<N_R0_Q4_K, constant ggml_metal_kargs_mul_mv &>(args, src0, src1, dst, nullptr, tgpig, tiisg, sgitg);
}
"""

# prompts of 17 tokens or more: stock's kernel, which unpacks 16 weights in each thread
MM_FROM = "template<\n    typename S0, typename S1,\n    typename block_q, short nl, void (*dequantize_func)"
MM = [("kernel void kernel_mul_mm(", "kernel void kernel_mp_compact_mm("),
      ("    device const block_q * x = (device const block_q *)(src0 + args.nb01*(r0 + lr0) + offset0) + offset1;\n",
       "    const int blocks = args.ne00/256;\n    device const uchar * x = (device const uchar *) src0 + (ulong) (r0 + lr0)*(blocks*132);\n"),
      ("    const uint64_t offset0 = (i12/FC_mul_mm_r2)*args.nb02 + (i13/FC_mul_mm_r3)*args.nb03;\n    const short    offset1 = il0/nl;\n", ""),
      ("            mul_mm_dequant<S0, block_q, nl, dequantize_func, T0, T1>::apply(x, il, temp_a, lut);\n", "            mp_compact_16(x, blocks, loop_k + 16*il0, temp_a);\n"),
      ("        x  = (il < 2) ? x + (2 + nl - 1)/nl : x;\n", "")]
MM_NAMED = '\ntemplate [[host_name("kernel_mp_compact_mm")]] kernel mul_mm_t kernel_mp_compact_mm<half, half, block_q4_K, QK_NL, dequantize_q4_K, float, float>;\n'

# long prompts
WEIGHTS_MARK = "// Rows for the CPU: the same half values, as FP32 and row by row.\n"
WEIGHTS = r"""// The same for the compact order.
kernel void kernel_mp_m2_weights_compact(constant mp_m2_args & a [[buffer(0)]], device const uchar * w [[buffer(1)]], device half4 * out [[buffer(2)]], uint2 at [[thread_position_in_grid]]) {
    const uint i = at.x, r8 = at.y, blocks = a.K/256;
    half4x4 v[8];
    FOR_UNROLL (short r = 0; r < 8; ++r) mp_compact_16(w + ulong(r8*8 + r)*(blocks*132), blocks, i*16, v[r]);
    device half4 * to = out + ulong(r8/4)*(8*a.K) + i*128 + (r8%4)*16;
    FOR_UNROLL (short k = 0; k < 16; ++k) {
        device half4 * line = to + (k/8)*64 + (k%8)*2;
        line[0] = half4(v[0][k/4][k%4], v[1][k/4][k%4], v[2][k/4][k%4], v[3][k/4][k%4]);
        line[1] = half4(v[4][k/4][k%4], v[5][k/4][k%4], v[6][k/4][k%4], v[7][k/4][k%4]);
    }
}
"""


def _change(text, changes):
    for old, new in changes:
        text = replace_once(text, old, new)
    return text


def rows():
    """The kernels for 2 to 16 tokens."""
    body = checks.KERNELS[checks.KERNELS.index("template<short NT, short RT, short SPAN>"):checks.KERNELS.index("@NAMES@")]
    names = [f'template [[host_name("{ROWS_NAME}")]] kernel mul_mv_mma_t kernel_mp_rows_compact<%d, %d, %d>;' % (nt, rt, nt, rt, 2 if rt == 1 else 1)
             for nt in (1, 2, 4) for rt in (1, 2)]
    return "\n// The same for the compact order.\n" + _change(body, ROWS) + "\n".join(names) + "\n"


def one_row(text):
    """The kernel for one token, made from stock's in mul_mv.metal."""
    first = text.index(ONE_FROM)
    return "\n" + _change(text[first:text.index("\n}\n", first) + 3], ONE_ROW) + ONE_NAMED


def short_prompt(text):
    """The kernel for 17 tokens and more, made from stock's in mul_mm.metal."""
    first = text.index(MM_FROM)
    return "\n" + _change(text[first:text.index("\n}\n", first) + 3], MM) + MM_NAMED


def _last(text, mark):
    """The place of the last use of a mark: a definition after its declarations."""
    return text.rindex(mark)


def shaders(src):
    src = dict(src)
    src[UNPACK] = src[UNPACK].rstrip("\n") + "\n" + HELPER
    src[FEW] += rows()
    src[ONE] += one_row(src[ONE])
    src[SHORT] += short_prompt(src[SHORT])
    src[MATMUL] = replace_once(src[MATMUL], WEIGHTS_MARK, WEIGHTS + WEIGHTS_MARK)
    return src


def apply(src):
    """On top of fast mode with t_m4_checks."""
    src = shaders(src)
    src[DEVICE_H] = src[DEVICE_H].rstrip("\n") + "\n" + DECLARE
    src[DEVICE_M] = replace_once(src[DEVICE_M], GET_ID, PLACE + GET_ID + "    if (mp_compact_is(t)) return mp_compact_plain(t);\n")

    text = src[BACKEND]
    mark = "// backend device\n\nstatic const char * ggml_backend_metal_device_get_name("
    text = replace_once(text, mark, TYPE + "\n" + mark)
    text = replace_once(text, "    return buffer->iface.free_buffer == ggml_backend_metal_buffer_shared_free_buffer ||\n",
                        "    return buffer->iface.free_buffer == mp_compact_free_buffer ||\n           buffer->iface.free_buffer == ggml_backend_metal_buffer_shared_free_buffer ||\n")
    text = replace_once(text, "static bool ggml_backend_buffer_is_metal(ggml_backend_buffer_t buffer);\n",
                        "static bool ggml_backend_buffer_is_metal(ggml_backend_buffer_t buffer);\nstatic void mp_compact_free_buffer(ggml_backend_buffer_t buffer);\n"
                        "static const char * mp_compact_get_name(ggml_backend_buffer_type_t buft);\n")
    src[BACKEND] = replace_once(text, "        buft->iface.get_name == ggml_backend_metal_buffer_type_shared_get_name ||\n        buft->iface.get_name == ggml_backend_metal_buffer_type_private_get_name ||\n",
                                "        buft->iface.get_name == mp_compact_get_name ||\n        buft->iface.get_name == ggml_backend_metal_buffer_type_shared_get_name ||\n"
                                "        buft->iface.get_name == ggml_backend_metal_buffer_type_private_get_name ||\n")

    text = src[DEVICE]
    text = replace_once(text, "static bool mp_muse_uniform(const ggml_tensor * w) {\n", "static bool mp_muse_uniform(const ggml_tensor * w) {\n    if (mp_compact_is(w)) return false;     // checked while loading\n")
    text = replace_once(text, 'mp_m2_part(dev, "CHECKS") && mp_muse_uniform(op->src[0]);\n}\n',
                        'mp_m2_part(dev, "CHECKS") && (mp_compact_fits(op) || mp_muse_uniform(op->src[0]));\n}\n'
                        'extern "C" bool mp_compact_checks(ggml_metal_library_t lib, const ggml_tensor * op) { return mp_compact_fits(op) && mp_checks_on(lib, op); }\n')
    # 32 rows of 6,656 columns at a time: 0.226 ms for 19,968 rows and 8 tokens on the M4 Max, 16 rows 0.235. The usual order takes as long with both.
    text = replace_once(text, "(op->src[0]->ne[0] > 8192 || tiling.rt == 1) && tiling.nt == 4 && mp_checks_on(lib, op)",
                        "(op->src[0]->ne[0] > 8192 || (tiling.rt == 1 && !mp_compact_fits(op))) && tiling.nt == 4 && mp_checks_on(lib, op)")
    line = '    if (mp_checks_on(lib, op)) snprintf(base, 256, "kernel_mp_rows_q4_K_bits_nt%d_rt%d", nt, rt);\n'
    text = replace_once(text, line, line + f'    if (mp_compact_checks(lib, op)) snprintf(base, 256, "{ROWS_NAME}", nt, rt);\n')
    first = text.index("ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mm(")
    head, tail = text[:first], text[first:]
    line = '    snprintf(base, 256, "kernel_mul_mm%s_%s_%s%s", infix, ggml_type_name(tsrc0), ggml_type_name(tsrc1), suffix);\n'
    tail = tail.replace(line, line + '    if (mp_compact_fits(op)) snprintf(base, 256, "kernel_mp_compact_mm");\n', 1)
    first = tail.index("ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv(")
    mid, tail = tail[:first], tail[first:]
    line = '    snprintf(base, 256, "kernel_mul_mv_%s_%s%s", ggml_type_name(tsrc0), ggml_type_name(tsrc1), suffix);\n'
    if line not in tail or "kernel_mp_compact_mm" not in mid:
        raise ValueError("The pinned source has other names for the kernels")
    src[DEVICE] = head + mid + tail.replace(line, line + '    if (mp_compact_fits(op)) snprintf(base, 256, "kernel_mp_compact_mv");\n', 1)

    text = src[HOST]
    weights = "ggml_metal_encoder_set_buffer  (enc, ggml_metal_get_buffer_id(op->src[0]), 1);"
    for name, rule in (("mul_mat_mma", "mp_compact_checks(lib, op)"), ("mul_mat_mv", "mp_compact_fits(op)"), ("mul_mat_impl", "mp_compact_fits(op)")):
        first = _last(text, f"static int ggml_metal_op_{name}(ggml_metal_op_t ctx, int idx) {{\n")
        # the last one in mul_mat_impl belongs to prompts, the one before to a few rows without a kernel here
        end = text.index("\n}\n", first)
        at = text.rindex(weights, first, end)
        text = text[:at] + weights.replace("ggml_metal_get_buffer_id(op->src[0])", f"{rule} ? mp_compact_place(op->src[0]) : ggml_metal_get_buffer_id(op->src[0])") + text[at + len(weights):]
    text = replace_once(text, 'const std::string unpack = std::string("kernel_mp_m2_weights_") + ggml_type_name(w->type);',
                        'const bool small = mp_compact_fits(op);\n    const std::string unpack = std::string("kernel_mp_m2_weights_") + (small ? "compact" : ggml_type_name(w->type));')
    line = "    ggml_metal_encoder_set_pipeline(enc, weights);\n    ggml_metal_encoder_set_buffer(enc, ggml_metal_get_buffer_id(w), 1);\n"
    src[HOST] = replace_once(text, line, line.replace("ggml_metal_get_buffer_id(w)", "small ? mp_compact_place(w) : ggml_metal_get_buffer_id(w)"))
    return src


# For build_t_muse_halves: its three kernels that read the weights.
SHARE = {
    "kernel_mp_flat_rows_1": ("kernel_mp_flat_rows_compact", r"""
kernel void kernel_mp_flat_rows_compact(constant mp_share_args & a [[buffer(0)]], device const uchar * w [[buffer(1)]],
        device float * scales [[buffer(2)]], uint row [[thread_position_in_grid]]) {
    const int blocks = a.K/256;
    device const half2 * pairs = (device const half2 *) (w + ulong(row)*(blocks*132) + blocks*128);
    float top = 1e-30f;
    for (int b = 0; b < blocks; ++b) {
        const float2 v = float2(pairs[b]);
        top = max(top, max(abs(v.y), abs(15*v.x - v.y)));
    }
    scales[row] = top/127;
}
"""),
    "kernel_mp_share_unpack": ("kernel_mp_share_unpack_compact", r"""
kernel void kernel_mp_share_unpack_compact(constant mp_share_args & a [[buffer(0)]], device const uchar * w [[buffer(1)]],
        device const float * scales [[buffer(2)]], device char4 * out [[buffer(3)]],
        uint m [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const int blocks = a.K/256;
    w += ulong(m)*(blocks*132);
    out += ulong(m)*(a.K/4);
    const float to_codes = 256/scales[m];
    for (int b = 0; b < blocks; ++b) {
        const float2 pair = float2(((device const half2 *) (w + blocks*128))[b])*to_codes;
        const ushort step = ushort(rint(pair.x)), zero = ushort(rint(128*256 + 128 - pair.y));
        const uint four = ((device const uint *) (w + b*128))[lane];
        const ushort4 lo = (ushort4(as_type<uchar4>(four & 0x0f0f0f0fu))*step + zero) >> 8;
        const ushort4 hi = (ushort4(as_type<uchar4>((four >> 4) & 0x0f0f0f0fu))*step + zero) >> 8;
        out[64*b + 2*lane]     = as_type<char4>(uchar4(lo.x, hi.x, lo.y, hi.y) ^ uchar4(128));
        out[64*b + 2*lane + 1] = as_type<char4>(uchar4(lo.z, hi.z, lo.w, hi.w) ^ uchar4(128));
    }
}
"""),
    "kernel_mp_pieces_apart": ("kernel_mp_pieces_apart_compact", r"""
kernel void kernel_mp_pieces_apart_compact(constant mp_share_args & a [[buffer(0)]], device const uchar * w [[buffer(1)]], device const uint * list [[buffer(2)]],
        device const float * scales [[buffer(3)]], device half * out [[buffer(4)]], uint row [[threadgroup_position_in_grid]], ushort lane [[thread_index_in_simdgroup]]) {
    const int most = a.unused, blocks = a.K/256;
    w += ulong(row)*(blocks*132);
    const float to_codes = 256/scales[row];
    for (int t = 0; t < a.N; ++t) for (int i = lane; i < most; i += 32) {
        const uint p = list[t*most + i];
        half v = 0;
        if (p != MP_APART_NONE) {
            const float2 pair = float2(((device const half2 *) (w + blocks*128))[p/256])*to_codes;
            const ushort step = ushort(rint(pair.x)), zero = ushort(rint(128*256 + 128 - pair.y));
            v = half(int(((w[p/256*128 + p%256/2] >> (p%2*4) & 15)*step + zero) >> 8 & 255) - 128);
        }
        out[(ulong(t)*a.M + row)*most + i] = v;
    }
}
"""),
}


def share(src):
    """The Neural Engine's part of long prompts, on top of t_muse_halves."""
    src, text = dict(src), src[HOST]
    text = replace_once(text, "r.offs += size_t(first)*(K/256)*144; return r; }", "r.offs += size_t(first)*(K/256)*(small ? 132 : 144); return r; }")
    text = replace_once(text, "int K, N, pitch, first; uint64_t value;\n", "int K, N, pitch, first; uint64_t value; bool small;\n")
    for old, (new, _) in SHARE.items():
        text = replace_once(text, f'run(ctx, "{old}"', f'run(ctx, small ? "{new}" : "{old}"')
    text = replace_once(text, "mp_share_steps share = { op, area, ggml_metal_get_buffer_id(w), ", "mp_share_steps share = { op, area, small ? mp_compact_place(w) : ggml_metal_get_buffer_id(w), ")
    text = replace_once(text, "args.M - area.rows, 0 };\n", "args.M - area.rows, 0, small };\n")
    src[HOST] = text
    src[MATMUL] += "#ifndef GGML_METAL_HAS_TENSOR\n// Weights in the compact order of build_t_compact.\n" + "".join(code for _, code in SHARE.values()) + "#endif\n"
    return src
