"""Share one compact IQ4_XS activation gather across adjacent output panels."""

from textwrap import indent

from . import build_proof
from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_prefill_v2 import MATMUL
from .build_short_q6 import HASHES

MODES = ("control", "compactTwin")
ENTRY = "kernel void kernel_mp_compact_glu("
START = "    const device char * src0 = tiitg < 64 ? gate : up;"
GUARD = """    if (args.tile_width == 64 && count > 0 && count <= 32 &&
        args.ne0 >= 64 && args.ne0%64 == 0 && args.ne00 >= 512 && args.ne00%256 == 0) {
        if ((tgpig.y & 1u) != 0u) return;
"""

# Both panels have exactly the original 32 gate and 32 up rows. Stage the
# second in unused scratch, leaving room for 32 shared FP16 activations.
# The barrier before the first write covers both disjoint panels.
LOOP = """    uint nibble_stream[2] = {};
    uint upper_stream[2] = {};
    float block_scale[2] = {};
    for (int k = 0; k < args.ne00; k += 32) {
        const auto lo = (half2x4)(*(const device float2x4 *)(act[0] + k));
        FOR_UNROLL (short panel = 0; panel < 2; ++panel) {
            const device block_iq4_xs * b = (const device block_iq4_xs *)(
                (const device char *)src + panel*32*args.nb01) + k/256;
@DECODE@
            if (panel == 0) threadgroup_barrier(mem_flags::mem_threadgroup);
            const int pos = panel*64*32 + (tiitg/2)*32 + (tiitg%2)*8;
            *(threadgroup half2x4 *)(weights + pos) = low;
            *(threadgroup half2x4 *)(weights + pos + 16) = high;
        }
        *(threadgroup half2x4 *)(tokens + 8*tiitg) = lo;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        mm.run(a0, w, sum0);
        if (count > 16) mm.run(a1, w, sum1);
        mm.run(a0, w_next, sum2);
        if (count > 16) mm.run(a1, w_next, sum3);
    }
"""


def twin(body):
    """Keep the control's input addressing, decode, MPP descriptor and GLU math."""
    if (
        body.count("mm.run(") != 4
        or body.count("const uint count = descriptor[2];") != 1
    ):
        raise ValueError("Unexpected compact expert kernel")
    setup = body[body.index(START) : body.index("    uint nibble_stream = 0;")]
    setup = replace_once(setup, "act[2];", "act[1];")
    setup = replace_once(setup, "int i = 0; i < 2;", "int i = 0; i < 1;")
    setup = replace_once(
        setup, "shmem + 64*32*sizeof(half)", "shmem + 2*64*32*sizeof(half)"
    )
    setup = (
        setup[: setup.index("    auto a2 =")]
        + (
            "    auto w_next = WeightTile(weights + 64*32, dextents<int32_t, 2>(32, 64));\n"
        )
        + setup[setup.index("    mpp::tensor_ops::matmul2d<") :]
    )
    first = body.index("            const int group = (k/32)%8;")
    decode = body[first : body.index("\n            threadgroup_barrier(", first)]
    for name in ("nibble_stream", "upper_stream", "block_scale"):
        if name not in decode:
            raise ValueError("Missing IQ4_XS scale stream")
        decode = decode.replace(name, name + "[panel]")
    loop = replace_once(LOOP, "@DECODE@", decode)

    # Four 16 x 64 FP32 results still fit in 16 KiB. The second pair now
    # represents columns 32..63 of the same rows, not another 32 tokens.
    tail = body[body.index("    threadgroup float * result =") :]
    tail = replace_once(tail, "if (count > 32) sum2.store", "sum2.store")
    tail = replace_once(
        tail, "if (count > 48) sum3.store", "if (count > 16) sum3.store"
    )
    start = tail.index("        device half * y =")
    store = tail[start : tail.rindex("\n    }")]
    store = replace_once(store, "args.ne0 + first;", "args.ne0 + first + panel*32;")
    store = replace_once(store, "result + r*64 + x", "result + (panel*32 + r)*64 + x")
    tail = (
        tail[:start]
        + "        FOR_UNROLL (short panel = 0; panel < 2; ++panel) {\n"
        + indent(store, "    ")
        + "\n        }\n    }\n"
    )
    finish = "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    return (
        GUARD
        + indent(setup + loop + finish + tail, "    ")
        + "        return;\n    }\n"
    )


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = build_proof.patch_sources(raw, "control")
    if mode == "control":
        return src
    if "const size_t smem = wide ? 64*64*sizeof(float)" not in src[HOST]:
        raise ValueError("Expected 16 KiB compact scratch")
    shader = src[MATMUL]
    first = shader.index(ENTRY)
    body = shader[first : shader.index("\n}", first)]
    src[MATMUL] = replace_once(
        shader, body, replace_once(body, START, twin(body) + START)
    )
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
