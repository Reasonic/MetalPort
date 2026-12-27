"""Share recurring FP32 query and key loads across four state-row groups."""

from . import build_proof
from .build_decode_rows import DEVICE
from .build_moe import build_variants, replace_once
from .build_prefill_v2 import DELTA
from .build_short_q6 import HASHES

MODES = ("control", "stateReuse")
SELECT = """    const bool share_inputs = ne20 == 128 && ne30 == 1 && K == 1 &&
            op->src[2]->ne[2] >= 1024 &&
            op->src[0]->type == GGML_TYPE_F32 && op->src[1]->type == GGML_TYPE_F32;
    snprintf(base, 256, "kernel_gated_delta_net_%s_%d%s",
             ggml_type_name(op->src[0]->type), nsg, share_inputs ? "_shared" : "");"""

ORIGINAL = """            const float4 kt = *(device const packed_float4 *)(key + t*args.ns12);
            const float4 qt = *(device const packed_float4 *)(query + t*args.ns02);"""

# Every SIMD group updates its own four state rows but shares the same
# head and sequence. Alternate slabs so a writer cannot overtake a reader.
# At the barrier for step 4 all readers of slab 0 have finished before
# anyone starts overwriting slab 0 at step 8. No speculative tail reads.
SHARED = """            float4 kt, qt;
            if (ShareInputs) {
                if ((t & 3) == 0) {
                    const int step = t + int(ty);
                    if (step < args.ne22) {
                        const uint dst_slot = uint(step & 7)*32u + tx;
                        qk_slab[dst_slot] = *(device const packed_float4 *)(key + step*args.ns12);
                        qk_slab[dst_slot+256u] = *(device const packed_float4 *)(query + step*args.ns02);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                const uint src_slot = uint(t & 7)*32u + tx;
                kt = qk_slab[src_slot];
                qt = qk_slab[src_slot+256u];
            } else {
                kt = *(device const packed_float4 *)(key + t*args.ns12);
                qt = *(device const packed_float4 *)(query + t*args.ns02);
            }"""


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = build_proof.patch_sources(raw, "control")
    if mode == "control":
        return src
    dev = src[DEVICE]
    start = dev.index("ggml_metal_library_get_pipeline_gated_delta_net(")
    base = '    snprintf(base, 256, "kernel_gated_delta_net_%s_%d", ggml_type_name(op->src[0]->type), nsg);'
    end = dev.index("\n}", start)
    if "const int nsg = op->src[2]->ne[0]/32;" not in dev[start:end]:
        raise ValueError("Unexpected GDN grid")
    src[DEVICE] = dev[:start] + replace_once(dev[start:end], base, SELECT) + dev[end:]
    shader = src[DELTA]
    begin = shader.index("        if (args.ne22 >= 1024) {")
    stop = shader.index("        } else {\n        for (int t = 0; t < args.ne22;", begin)
    loop = shader[begin:stop]
    if loop.count("simd_sum(") != 2 or "t=0;t<args.ne22;++t" not in loop:
        raise ValueError("Unexpected long-prompt recurrence")
    shader = shader[:begin] + replace_once(loop, ORIGINAL, SHARED) + shader[stop:]
    signature = "template<short NSG>\nkernel void kernel_gated_delta_net_impl("
    shader = replace_once(shader, signature, signature.replace("NSG>", "NSG, bool ShareInputs = false>"))
    first = shader.index("    const uint tx = tpitg.x;")
    shader = shader[:first] + """    threadgroup float4 qk_slab[ShareInputs ? 512 : 1];
""" + shader[first:]
    symbol = 'template [[host_name("kernel_gated_delta_net_f32_4")]] kernel kernel_gated_delta_net_t kernel_gated_delta_net_impl<4>;'
    variant = symbol.replace("f32_4", "f32_4_shared").replace("<4>", "<4, true>")
    src[DELTA] = replace_once(shader, symbol, symbol + "\n" + variant)
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
