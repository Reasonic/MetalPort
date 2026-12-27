"""Compute Q4_K minimum-correction sums once in the verifier's SwiGLU."""

from . import build_proof
from .build_decode_rows import MV
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_short_q6 import HASHES

MODES = ("control", "verifyRouteSums")

# An unmatched route owns sixteen consecutive values. With a pair, each
# peer owns eight values of both routes. Two lanes of each SIMD group
# write the same two FP32 outputs as the ordinary joint kernel.
OWNER = """    const uint dest = sg < 4 ? route.y : route.z;
    const uint physical = dest;
    const uint row = group.x*16u + (route.w==2 ? uint(sg) : uint(route.w)*4u + sg%4u)*rows;
"""

# The existing dispatch barrier publishes both the ordinary activations
# and their sums. Store the latter in the order used by the Q4_K decoder:
# 2 blocks x 2 halves x 4 slices, each with offsets 0, 32, 128 and 160.
FINISH = """    if (lane < rows) {
        const float value = (g/(1.0f + exp(-g)))*u;
        output[physical*512 + row+lane] = value;
        scratch[32 + sg*rows + lane] = value;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0 && sg%4 == 0) {
        float sum = 0.f;
        for (short i = 0; i < 8; ++i) {
            sum += scratch[32 + sg*rows + i];
        }
        const uint owner = (row/256u)*8u + (row/64u%2u)*4u + (row/8u%4u);
        const uint component = (row/128u%2u)*2u + (row/32u%2u);
        device float * sums = (device float *)(plan+32);
        sums[physical*64u + owner*4u + component] = sum;
    }
}"""

LOAD = """        for (short i = 0; i < 8; ++i) {
            yl[i+0] = y4[i+  0];
            yl[i+8] = y4[i+ 32];
            yh[i+0] = y4[i+128];
            yh[i+8] = y4[i+160];
        }

"""


def kernels(shader):
    a = shader.index("kernel void kernel_mp_joint_glu(")
    b = shader.index("    const uint dest =", a)
    c = shader.index("    const ulong base =", b)
    d = shader.index("    if (lane < rows) output[physical*512", c)
    if "constexpr uint rows = 2;" not in shader[a:b] or "route.w==2 ? sg" not in shader[b:c]:
        raise ValueError("Unexpected joint row schedule")
    glu = replace_once(shader[a:b] + OWNER + shader[c:d] + FINISH,
                       "kernel_mp_joint_glu", "kernel_mp_route_sums_glu")
    a = shader.rindex("template<", 0, shader.index("void mp_joint_dot("))
    b = shader.index("        float4 sumy =", a)
    c = shader.index("        device const uint16_t * sc =", b)
    d = shader.index("kernel void kernel_mp_joint_down(", c)
    if "constexpr int nb = 2;" not in shader[a:b] or shader[b:c].count("sumy[") != 4:
        raise ValueError("Unexpected Q4_K minimum correction")
    dot = replace_once(shader[a:b] + LOAD + shader[c:d], "mp_joint_dot", "mp_summed_dot")
    dot = replace_once(dot, "ushort sgitg) {", "ushort sgitg, float4 sumy) {")
    down = shader[d:shader.index("\n}", d)+2]
    down = replace_once(down, "kernel_mp_joint_down", "kernel_mp_route_sums_down")
    down = replace_once(down, "    mp_joint_dot<4>(",
                        """    const device float4 * sums = (const device float4 *)(plan+32);
    mp_summed_dot<4>(""")
    down = replace_once(down, "lane, row);", "lane, row, sums[physical*16u + lane%16u]);")
    return "\n" + glu + "\n" + dot + down + "\n"


SELECT = """                    return p;
                };
                // mp_plan_buffer already requires a 16-byte-aligned dead
                // private projection disjoint from every live tensor.
                bool sums = ne01 == 512 && ggml_nbytes(nodes[scratch]) >= 512 + 32*64*sizeof(float) &&
                            props_dev->max_theadgroup_memory_size >= 48*sizeof(float);
                auto init = acquire(sums ? "kernel_mp_route_sums_glu" : "kernel_mp_joint_glu");
                auto consume = acquire(sums ? "kernel_mp_route_sums_down" : "kernel_mp_joint_down");
                if (sums && (!init.pipeline || !consume.pipeline ||
                            ggml_metal_pipeline_max_theads_per_threadgroup(init) < 256 ||
                            ggml_metal_pipeline_max_theads_per_threadgroup(consume) < 64)) {
                    sums = false;
                    init = acquire("kernel_mp_joint_glu");
                    consume = acquire("kernel_mp_joint_down");
                }
                auto bind = [&](auto p) {
"""


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = build_proof.patch_sources(raw, "control")
    if mode == "control":
        return src
    host = src[HOST]
    marker = '                bind("kernel_mp_joint_glu");'
    start = host.rindex("                auto bind = ", 0, host.index(marker))
    stop = host.index("                return 4;", host.index(marker))
    body = replace_once(host[start:stop], "auto bind =", "auto acquire =")
    line = "                    ggml_metal_encoder_set_pipeline(enc, p);"
    body = replace_once(body, line, SELECT + line)
    body = replace_once(body, 'bind("kernel_mp_plan");', 'bind(acquire("kernel_mp_plan"));')
    body = replace_once(body, marker, "                bind(init);")
    body = replace_once(body, 'bind("kernel_mp_joint_down");', 'bind(consume);')
    body = replace_once(body, "enc, 32*sizeof(float), 0", "enc, (sums ? 48 : 32)*sizeof(float), 0")
    body = replace_once(body, "enc, ne01/4,1,32,32,2,1", "enc, sums ? ne01/16 : ne01/4,1,32,32,sums ? 8 : 2,1")
    trace = '                    std::fprintf(stderr,"MP_JOINT '
    body = replace_once(body, trace, '                    if (sums) std::fprintf(stderr,"MP_ROUTE_SUMS 32 512\\n");\n' + trace)
    src[HOST] = host[:start] + body + host[stop:]
    src[MV] += kernels(src[MV])
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
