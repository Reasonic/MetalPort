"""Opt-in: checks of 9 to 16 rows get the short-check kernels, which stopped at 8. On top of freeze A.

Experts (equal experts read once per pair of slots), the recurrent window and the norms: same arithmetic as at 2 to 8 rows.
Dense tiles and sparse attention tiles: NOT bit-exact, only in modes based on the tile builds.
Tile modes also send the small projections of 5 to 8 rows to the stock few-row matrix kernels (not bit-exact).
MP_WIDE switches parts for measuring: 1 experts, 2 dense tiles, 4 attention, 8 window + norm, 16 slim tiles, 32 small projections,
64 dense tiles with half inputs and eight SIMD groups for 9 to 16 rows, instead of part 2's (at 2 to 8 rows the parent's are faster).
128 experts of 17 to 31 rows (needs 1), which the prompt's kernels also read once per row.
256 dense tiles in the form of atlas's map (32 inputs per turn), for 2 to 16 rows, before 64 and the parent's: only in unitWide.
Unset = 239, in unitWide 495: all but the slim tiles, which lost to the stock kernels.
Modes ending in Rows add the GPU timestamps of build_t_rows_trace.py.
"""
import hashlib
from pathlib import Path

from . import build_t_rows_trace as rows
from .build_decode_rows import DEVICE, MV
from .build_fusion_v5 import TABLE
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .t_decode_tile_kernel import DENSE, SLIM

# Staging names a build after this file only.
PARENT_SHA = "6e61c4639db1"
if hashlib.sha256(Path(rows.__file__).read_bytes()).hexdigest()[:12] != PARENT_SHA:
    raise ImportError("Parent builder changed: update PARENT_SHA")

TILE, SSM = "kernels/mul_mm_tensor.metal", "kernels/ssm.metal"
BASES = {"exactWide": "finalExactChain", "tileWide16": "finalTileChain", "fastWide": "fastTileChain", "unitWide": "fastTileChain", "headWide": "fastHeadChain"}
MODES = tuple(BASES) + tuple(m + "Rows" for m in BASES)
HASHES = rows.HASHES

SWITCH = r"""
#include <cstdlib>
// Most rows a part covers.
static int64_t mp_wide_rows(int part) {
    static const char * e = std::getenv("MP_WIDE");
    static const int on = e ? std::atoi(e) : 239;
    return (on & part) ? (part == 128 ? 31 : 16) : 8;
}
"""

EXPERT = r"""
// Slots holding one expert, 128 slots in four words.
inline uint4 mp_wide16_match(device const char * ids, ulong stride, uint slots, int expert, ushort lane) {
    uint4 m;
    FOR_UNROLL (uint w = 0; w < 4; ++w) {
        const uint a = lane + 32u*w;
        m[w] = simd_sum(a < slots && ((device const int *)(ids + (a/8u)*stride))[a%8u] == expert ? 1u << lane : 0u);
    }
    return m;
}
inline uint2 mp_wide16_peer(uint4 m, uint slot) {
    const uint word = slot >> 5, bit = 1u << (slot & 31u), low = bit - 1u, up = ~(bit | low);
    uint4 before = 0, after = 0;
    FOR_UNROLL (uint w = 0; w < 4; ++w) {
        before[w] = w < word ? m[w] : w == word ? m[w] & low : 0u;
        after[w] = w > word ? m[w] : w == word ? m[w] & up : 0u;
    }
    const uint4 n = popcount(before);
    if ((n.x + n.y + n.z + n.w) & 1u) {
        for (int w = 3; w >= 0; --w) if (before[w]) return uint2(32u*w + 31u - clz(before[w]), 1u);
    }
    for (uint w = 0; w < 4; ++w) if (after[w]) return uint2(32u*w + ctz(after[w]), 0u);
    return uint2(slot, 2u);
}
"""

EXPERT32 = r"""
// The same for 256 slots in eight words.
inline uint2 mp_wide32_peer(device const char * ids, ulong stride, uint slots, int expert, ushort lane, uint slot) {
    uint before = 0, last = 0, next = 0xffffffffu;
    for (uint w = 0; w < 8 && 32u*w < slots; ++w) {
        const uint a = lane + 32u*w;
        const uint m = simd_or(a < slots && ((device const int *)(ids + (a/8u)*stride))[a%8u] == expert ? 1u << lane : 0u);
        const uint word = slot >> 5, bit = 1u << (slot & 31u);
        const uint low = w < word ? m : w == word ? m & (bit - 1u) : 0u, up = w > word ? m : w == word ? m & ~(bit | (bit - 1u)) : 0u;
        if (low) { before += popcount(low); last = 32u*w + 31u - clz(low); }
        if (up && next == 0xffffffffu) next = 32u*w + ctz(up);
    }
    return before & 1u ? uint2(last, 1u) : next != 0xffffffffu ? uint2(next, 0u) : uint2(slot, 2u);
}
"""

# One token run per four slots of the unit: ask for the token and the first input of each.
OLD_IN = """    const short t = l.get_multidimensional_index(ushort(0))[1];
    device const float * in = (device const float *)(x + ulong(min(t, short(T - 1)))*a.nb11) + lj;
    const float live = t < T;
"""
NEW_IN = """    device const float * in[4]; float live[4];
    FOR_UNROLL (ushort k = 0; k < 4; ++k) {
        const auto at = l.get_multidimensional_index(ushort(4*k));
        in[k] = (device const float *)(x + ulong(min(short(at[1]), short(T - 1)))*a.nb11) + at[0];
        live[k] = short(at[1]) < T;
    }
"""
OLD_FEED = """            device const float4 * y = (device const float4 *)(in + unit*128 + g*32);
            const float4 p = mp_near(live*y[0]), q = mp_near(live*y[4]);
            FOR_UNROLL (ushort v = 0; v < 4; ++v) { l[v] = p[v]; l[8 + v] = q[v]; }
"""
NEW_FEED = """            FOR_UNROLL (ushort k = 0; k < 4; ++k) {
                const float4 p = mp_near(live[k]*(*(device const float4 *)(in[k] + unit*128 + g*32)));
                FOR_UNROLL (ushort v = 0; v < 4; ++v) l[4*k + v] = p[v];
            }
"""


# Four neighbouring weights of one output row: inputs 32*g + j .. +3. The layer kernel of t_atlas_map.mm inside the engine.
UNIT = r"""
inline half4 mp_row_four(device const block_q5_K * p, int g, ushort j) {
    device const block_q5_K & x = p[g/8]; g %= 8;
    device const uint * u = (device const uint *)x.scales;
    const ushort s = 8*(g & 3), n = 4*(g & 1);
    const uint a = u[0] >> s, b = u[1] >> s, c = u[2] >> s;
    const uint gain = g < 4 ? a & 63 : (c & 15) | ((a >> 2) & 48), bias = g < 4 ? b & 63 : ((c >> 4) & 15) | ((b >> 2) & 48);
    const uint low = *(device const uint *)(x.qs + 32*(g/2) + j), high = *(device const uint *)(x.qh + j);
    return half4((float(x.d)*float(gain))*float4(as_type<uchar4>(((low >> n) & 0x0f0f0f0fu) | (((high >> g) & 0x01010101u) << 4))) - float(x.dmin)*float(bias));
}
inline half4 mp_row_four(device const block_q6_K * p, int g, ushort j) {
    device const block_q6_K & x = p[g/8]; g %= 8;
    const ushort seg = g & 3, top = g >> 2;
    const uint low = as_type<uint>(uchar4(*(device const packed_uchar4 *)(x.ql + 64*top + 32*(seg & 1) + j))), high = as_type<uint>(uchar4(*(device const packed_uchar4 *)(x.qh + 32*top + j)));
    return half4((float(x.d)*float(x.scales[2*g + j/16]))*(float4(as_type<uchar4>(((low >> (4*(seg >> 1))) & 0x0f0f0f0fu) | (((high >> (2*seg)) & 0x03030303u) << 4))) - 32.f));
}
inline half4 mp_row_four(device const block_q8_0 * p, int g, ushort j) {
    return half4(float(p[g].d)*float4(char4(*(device const packed_char4 *)(p[g].qs + j))));
}
template<typename B, short SG>
kernel void kernel_mp_rowunit(
        constant ggml_metal_kargs_mul_mv & a,
        device const char * w, device const char * x, device float * dst,
        threadgroup float * part [[threadgroup(0)]],
        uint2 tg [[threadgroup_position_in_grid]], ushort id [[thread_index_in_threadgroup]],
        ushort sg [[simdgroup_index_in_threadgroup]]) {
    using namespace mpp::tensor_ops;
    matmul2d<matmul2d_descriptor(16, 32, 32, false, true, false, matmul2d_descriptor::mode::multiply_accumulate), execution_simdgroup> mm;
    auto l = mm.template get_left_input_cooperative_tensor<half, half, float>();
    auto r = mm.template get_right_input_cooperative_tensor<half, half, float>();
    auto c = mm.template get_destination_cooperative_tensor<decltype(l), decltype(r), float>();
    const int r0 = tg.x*32;
    const short T = a.ne11;
    device const B * rows[8]; ushort j[8]; device const float * in[4]; bool live[4];
    FOR_UNROLL (ushort i = 0; i < 8; ++i) {
        const auto at = r.get_multidimensional_index(ushort(4*i));
        j[i] = at[0]; rows[i] = (device const B *)(w + ulong(min(r0 + int(at[1]), a.ne01 - 1))*a.nb01);
    }
    FOR_UNROLL (ushort k = 0; k < 4; ++k) {
        const auto at = l.get_multidimensional_index(ushort(4*k));
        live[k] = short(at[1]) < T;
        in[k] = (device const float *)(x + ulong(live[k] ? at[1] : 0)*a.nb11) + at[0];
    }
    FOR_UNROLL (ushort i = 0; i < 16; ++i) c[i] = 0;
    for (int g = sg; g < a.ne00/32; g += SG) {
        FOR_UNROLL (ushort i = 0; i < 8; ++i) {
            const half4 v = mp_row_four(rows[i], g, j[i]);
            r[4*i] = v[0]; r[4*i + 1] = v[1]; r[4*i + 2] = v[2]; r[4*i + 3] = v[3];
        }
        FOR_UNROLL (ushort k = 0; k < 4; ++k) {
            const half4 v = live[k] ? half4(mp_near(*(device const float4 *)(in[k] + g*32))) : half4(0);
            l[4*k] = v[0]; l[4*k + 1] = v[1]; l[4*k + 2] = v[2]; l[4*k + 3] = v[3];
        }
        mm.run(l, r, c);
    }
    FOR_UNROLL (ushort i = 0; i < 16; ++i) {
        const auto at = c.get_multidimensional_index(i);
        if (short(at[1]) < T) part[(sg*T + at[1])*32 + at[0]] = c[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (int i = id; i < T*32; i += 32*SG) {
        float sum = 0;
        FOR_UNROLL (short s = 0; s < SG; ++s) sum += part[s*T*32 + i];
        const int row = r0 + i%32;
        if (row < a.ne01) dst[ulong(i/32)*a.ne0 + row] = sum;
    }
}
typedef decltype(kernel_mp_rowunit<block_q8_0, 8>) kernel_mp_rowunit_t;
""" + "".join(f'template [[host_name("kernel_mp_rowunit_{q}_8")]] kernel kernel_mp_rowunit_t kernel_mp_rowunit<block_{q}, 8>;\n' for q in ("q5_K", "q6_K", "q8_0"))


def halves(text):
    """Atlas's map: an FP32 operand slows the unit four times. The parent's inputs already were rounded to half, only the type was float."""
    text = wider(text, "kernel_mp_check", "kernel_mp_rowhalf")
    text = replace_once(text, "l = mm.template get_left_input_cooperative_tensor<float, half, float>()", "l = mm.template get_left_input_cooperative_tensor<half, half, float>()")
    text = replace_once(text, "r = mm.template get_right_input_cooperative_tensor<float, half, float>()", "r = mm.template get_right_input_cooperative_tensor<half, half, float>()")
    return replace_once(text, "l[4*k + v] = p[v];", "l[4*k + v] = half(p[v]);")


def wider(text, old, new):
    text = replace_once(replace_once(text, OLD_IN, NEW_IN), OLD_FEED, NEW_FEED)
    return text.replace(old, new).replace(", lj = l.get_multidimensional_index(ushort(0))[0]", "")


def part(text, start):
    a = text.index(start)
    return text[a:text.index("\n}\n", a) + 3]


def apply(src, tiles, unit=False):
    # Which rows count as a check.
    src[HOST] = replace_once(src[HOST], "struct ggml_metal_op {\n", SWITCH + "\nstruct ggml_metal_op {\n")
    src[HOST] = replace_once(src[HOST], "output->ne[1] >= 2 && output->ne[1] <= 8 &&", "output->ne[1] >= 2 && output->ne[1] <= 16 &&")
    # Experts. The exact build folds them at 4 rows only, the tile builds at 2 to 8.
    exact = not tiles
    t = src[TABLE]
    anchor = "static bool mp_expert_check("
    t = t[:t.index(anchor)] + SWITCH + t[t.index(anchor):]
    most = "(mp_wide_rows(1) == 16 ? std::max<int64_t>(mp_wide_rows(128), 16) : %d)" % (4 if exact else 8)
    few = "(mp_wide_rows(1) == 16 ? 2 : 4)" if exact else "2"
    for old, new in (("ids->ne[0] == 8 && " + ("ids->ne[1] == 4 &&" if exact else "ids->ne[1] >= 2 && ids->ne[1] <= 8 &&"), f"ids->ne[0] == 8 && ids->ne[1] >= {few} && ids->ne[1] <= {most} &&"),
                     ("ids->ne[0]!=8 || " + ("ids->ne[1]!=4 ||" if exact else "ids->ne[1]<2 || ids->ne[1]>8 ||"), f"ids->ne[0]!=8 || ids->ne[1]<{few} || ids->ne[1]>{most} ||"),
                     ("nodes[0]->src[2]->ne[1]==4" if exact else "nodes[0]->src[2]->ne[1]>=2 && nodes[0]->src[2]->ne[1]<=8", f"nodes[0]->src[2]->ne[1]>={few} && nodes[0]->src[2]->ne[1]<={most}")):
        t = replace_once(t, old, new)
    src[TABLE] = t
    h = src[HOST]
    h = replace_once(h, "if (ne21 == 4 && ctx->use_fusion()) {" if exact else "if (ne21 >= 2 && ne21 <= 8 && ctx->use_fusion()) {", f"if (ne21 >= {few} && ne21 <= {most} && ctx->use_fusion()) {{")
    h = replace_once(h, 'bind("kernel_mp_joint_glu");' if exact else 'bind(ne21 == 4 ? "kernel_mp_joint_glu" : "kernel_mp_joint_glu_wide");',
                     'bind(ne21 == 4 ? "kernel_mp_joint_glu" : ' + ("" if exact else 'ne21 <= 8 ? "kernel_mp_joint_glu_wide" : ') + 'ne21 <= 16 ? "kernel_mp_joint_glu_wide16" : "kernel_mp_joint_glu_wide32");')
    three = "if (fusion && n == 3 && ggml_metal_fusion_get_id(fusion) == GGML_METAL_FUSION_MP_EXPERT) {"
    a = h.index("kernel_mp_joint_glu_wide16")   # the short branch, not the prompt's
    h = h[:a] + replace_once(h[a:], three, three.replace("n == 3 &&", f"n == 3 && ne21 {'== 4' if exact else '<= 8'} &&"))
    if exact:   # this parent only ever dispatched four rows of slots
        for old in ("ggml_metal_encoder_dispatch_threadgroups(enc, ne01/4,1,32,32,2,1);", "ggml_metal_encoder_dispatch_threadgroups(enc, down->ne[0]/16,1,32,32,2,1);"):
            h = replace_once(h, old, old.replace("1,32,32,2,1", "1,ne20*ne21,32,2,1"))
    new = part(src[MV], "kernel void kernel_mp_joint_glu(").replace("kernel_mp_joint_glu(", "kernel_mp_joint_glu_wide16(")
    a, b = new.index("    const int candidate"), new.index("    const int4 route")
    new = new[:a] + "    const uint2 pair = mp_wide16_peer(mp_wide16_match(ids, a.nbi1, uint(a.nei1)*8u, expert, lane), slot);\n" + new[b:]
    new = replace_once(new, "int4(expert, slot, peer, pair ? int(odd) : 2)", "int4(expert, slot, pair.x, pair.y)")
    src[MV] = src[MV].rstrip() + "\n" + EXPERT + new + EXPERT32 + replace_once(replace_once(new, "kernel_mp_joint_glu_wide16(", "kernel_mp_joint_glu_wide32("),
        "mp_wide16_peer(mp_wide16_match(ids, a.nbi1, uint(a.nei1)*8u, expert, lane), slot)", "mp_wide32_peer(ids, a.nbi1, uint(a.nei1)*8u, expert, lane, slot)")
    # The recurrent window with its norms, and the norm fold.
    h = replace_once(h, "cat->ne[0] != C || T < 1 || T > 8 ||", "cat->ne[0] != C || T < 1 || T > mp_wide_rows(8) ||")
    h = replace_once(h, "norm->ne[0] != 128 || norm->ne[2] > 8 ||", "norm->ne[0] != 128 || norm->ne[2] > mp_wide_rows(8) ||")
    h = replace_once(h, 'auto p = mp_late_pipeline(ctx, "kernel_mp_more_window");', 'auto p = mp_late_pipeline(ctx, T > 8 ? "kernel_mp_more_window16" : "kernel_mp_more_window");')
    h = replace_once(h, 'ggml_metal_encoder_set_pipeline(enc, mp_late_pipeline(ctx, "kernel_mp_more_window"));',
                     'ggml_metal_encoder_set_pipeline(enc, mp_late_pipeline(ctx, dims[1] > 8 ? "kernel_mp_more_window16" : "kernel_mp_more_window"));')
    h = replace_once(h, "ggml_metal_encoder_set_threadgroup_memory_size(enc, 8*32*16, 0);\n        ggml_metal_encoder_dispatch_threadgroups(enc, C/128,",
                     "ggml_metal_encoder_set_threadgroup_memory_size(enc, (dims[1] > 8 ? 16 : 8)*32*16, 0);\n        ggml_metal_encoder_dispatch_threadgroups(enc, C/128,")
    window = part(src[SSM], "kernel void kernel_mp_more_window(").replace("kernel_mp_more_window(", "kernel_mp_more_window16(")
    src[SSM] = src[SSM].rstrip() + "\n" + replace_once(window, "uint4 bits[11];", "uint4 bits[19];")
    if tiles:
        mark = "        op->src[1]->ne[1] >= 2 && op->src[1]->ne[1] <= 8 &&\n        op->src[1]->ne[2] == 1 && op->src[1]->ne[3] == 1) {"
        h = replace_once(h, mark, mark.replace("op->src[1]->ne[1] <= 8 &&", "(op->src[1]->ne[1] <= 8 ? !mp_wide_small(op) : mp_wide_tile(op)) &&"))
        h = replace_once(h, "if (T != 1 && (T > 8 || T != ctx->mp_verify_width)) return false;", "if (T != 1 && (T > (mp_wide_rows(32) == 16 ? 4 : 8) || T != ctx->mp_verify_width)) return false;")
        shape = r"""
// Projections that have a tile for 9 to 16 rows. Everything else keeps the prompt's kernels.
static bool mp_wide_tile(const ggml_tensor * op) {
    const auto * w = op->src[0];
    const bool q5 = w->type == GGML_TYPE_Q5_K, q6 = w->type == GGML_TYPE_Q6_K, q8 = w->type == GGML_TYPE_Q8_0;
    if (op->src[1]->ne[1] > 16 || !ggml_is_matrix(w) || w->ne[0] % 256 || !ggml_is_contiguous(op) || !ggml_is_contiguous(w) || ggml_get_src_scale(op, 0)) return false;
    if (mp_wide_rows(2) == 16 && ((q5 && w->ne[1] >= 4096) || (q6 && (w->ne[0] == 256 || w->ne[1] >= 65536) && w->ne[1] >= 4096) || (q8 && w->ne[0] <= 4096 && w->ne[1] >= 2048))) return true;
    return mp_wide_rows(16) == 16 && q8 && w->ne[0] >= 2048 && w->ne[1] >= 256 && w->ne[1] < 2048;
}
"""
        shape += r"""
// Small projections of 5 to 8 rows, which the stock few-row matrix kernels do faster.
static bool mp_wide_small(const ggml_tensor * op) {
    const auto * w = op->src[0];
    return mp_wide_rows(32) == 16 && op->src[1]->ne[1] >= 5 && w->ne[1] >= 64 &&
        (w->type == GGML_TYPE_BF16 || w->type == GGML_TYPE_F32 || (w->type == GGML_TYPE_Q8_0 && w->ne[1] < 2048));
}
"""
        anchor = "static int ggml_metal_op_mul_mat_impl(ggml_metal_op_t ctx, int idx) {\n"
        h = replace_once(h, anchor, shape + anchor)
        h = replace_once(h, "if (use_sparse && ne01 >= 2 && ne01 <= 8 && ne03 == 1", "if (use_sparse && ne01 >= 2 && ne01 <= mp_wide_rows(4) && ne03 == 1")
        d = src[DEVICE]
        d = replace_once(d, "if (verify_width >= 2 && verify_width <= 8 && verify_width == ne11 && op->op == GGML_OP_MUL_MAT &&",
                         "if (verify_width >= 2 && verify_width <= 16 && verify_width == ne11 && op->op == GGML_OP_MUL_MAT &&")
        d = replace_once(d, 'slim ? "kernel_mp_slim_%s_%d" : "kernel_mp_check_%s_%d"',
                         'slim ? (ne11 > 8 ? "kernel_mp_rowslim16_%s_%d" : "kernel_mp_slim_%s_%d") : ne11 > 8 ? "kernel_mp_check16_%s_%d" : "kernel_mp_check_%s_%d"')
        d = replace_once(d, "(q8 && n0 <= 4096 && n1 >= 2048)) &&\n            ggml_metal_device_get_props",
                         "(q8 && n0 <= 4096 && n1 >= 2048) || (q8 && ne11 > 8 && n0 >= 2048 && n1 >= 256 && n1 < 2048)) &&\n            ggml_metal_device_get_props")
        d = replace_once(d, "tile.smem = size_t(groups)*ne11*8*16;", "tile.smem = size_t(groups)*ne11*(slim ? 4 : 8)*16;")
        d = replace_once(d, "            ggml_metal_pipeline_with_params tile = ggml_metal_library_get_pipeline(lib, name);",
                         """            const bool halves = !slim && ne11 > 8 && mp_wide_halves();
            const bool unit = !slim && mp_wide_unit();
            const int groups = unit || (halves && ne00 >= 1024) ? 8 : old_groups;
            if (halves) snprintf(name, 256, "kernel_mp_rowhalf_%s_%d", ggml_type_name(tsrc0), groups);
            if (unit) snprintf(name, 256, "kernel_mp_rowunit_%s_8", ggml_type_name(tsrc0));
            ggml_metal_pipeline_with_params tile = ggml_metal_library_get_pipeline(lib, name);""")
        d = replace_once(d, "const int groups = slim ?", "const int old_groups = slim ?")
        d = replace_once(d, '"kernel_mp_check_%s_%d", ggml_type_name(tsrc0), groups);', '"kernel_mp_check_%s_%d", ggml_type_name(tsrc0), old_groups);')
        at = d.index("ggml_metal_pipeline_with_params ggml_metal_library_get_pipeline_mul_mv(")
        src[DEVICE] = d[:at] + """#include <cstdlib>
static constexpr bool MP_UNIT = %s;
static bool mp_wide_halves() {
    static const char * e = std::getenv("MP_WIDE");
    static const bool on = !e || (std::atoi(e) & 64);
    return on;
}
static bool mp_wide_unit() {
    static const char * e = std::getenv("MP_WIDE");
    static const bool on = MP_UNIT && (!e || (std::atoi(e) & 256));
    return on;
}
""".replace("%s", "true" if unit else "false") + d[at:]
        k = src[TILE]
        a = k.index("template<typename B, short SG>\nkernel void kernel_mp_check(")
        b = k.index("typedef decltype(kernel_mp_check<", a)
        if k[a:b].strip() != DENSE[:DENSE.index("typedef")].strip():
            raise ValueError("the parent's tile kernel changed")
        end = k.index("\n#endif", b)   # stay inside the block that defines the weight readers
        src[TILE] = k[:end] + "\n" + wider(DENSE, "kernel_mp_check", "kernel_mp_check16") + wider(SLIM, "kernel_mp_slim", "kernel_mp_rowslim16") + halves(DENSE) + (UNIT if unit else "") + k[end:]
    src[HOST] = h
    return src


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    name = mode.removesuffix("Rows")
    src = apply(rows.release.patch_sources(raw, BASES[name]), name != "exactWide", name == "unitWide")
    return rows.apply(src) if mode.endswith("Rows") else src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
