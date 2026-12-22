"""Share one unpacked expert tile between adjacent 64-token prompt groups."""

from textwrap import indent
from .build_moe import build_variants, replace_once
from .build_prefill_v2 import MATMUL
from .build_replay_conv import HASHES, patch_sources as replay

MODES = ("fused", "join80", "join96", "join128")

# The routing prepass emits consecutive descriptors for each expert. Merge
# only the first two, and only when both fit. The second group then exits.
MERGE = """
    uint count = descriptor[2];
    const uint tile = tgpig.x;
    constexpr uint capacity = MP_CAPACITY;
    if (tile > 0 && descriptor[-3] == expert) {
        if ((tile == 1 || descriptor[-6] != expert) && descriptor[-1] == 64 &&
            descriptor[-2] + 64 == offset && 64 + count <= capacity) return;
    } else if (count == 64 && tile+1 < routes[0] && descriptor[3] == expert &&
               descriptor[4] == offset+64 && 64 + descriptor[5] <= capacity) {
        count += descriptor[5];
    }
"""


def extend(body, capacity):
    extra = range(4, capacity // 16)
    banks = (capacity + 31) // 32
    body = replace_once(
        body,
        "    const uint count = descriptor[2];",
        MERGE.replace("MP_CAPACITY", str(capacity)),
    )
    body = replace_once(body, "act[2];", f"act[{banks}];")
    body = replace_once(body, "int i = 0; i < 2;", f"int i = 0; i < {banks};")
    for line, addition in [
        (
            "    auto a3 = InputTile(tokens + 48*32,  shape);",
            [f"    auto a{i} = InputTile(tokens + {i}*16*32, shape);" for i in extra],
        ),
        (
            "    auto sum3 = mm.get_destination_cooperative_tensor<InputTile, WeightTile, float>();",
            [
                f"    auto sum{i} = mm.get_destination_cooperative_tensor<InputTile, WeightTile, float>();"
                for i in extra
            ],
        ),
        (
            "        if (count > 32) *(threadgroup half2x4 *)(tokens + 32*32 + 8*tiitg) = hi;",
            [
                f"        if (count > {i * 32}) *(threadgroup half2x4 *)(tokens + {i}*32*32 + 8*tiitg) = (half2x4)(*(const device float2x4 *)(act[{i}] + k));"
                for i in range(2, banks)
            ],
        ),
        (
            "        if (count > 48) mm.run(a3, w, sum3);",
            [f"        if (count > {i * 16}) mm.run(a{i}, w, sum{i});" for i in extra],
        ),
    ]:
        body = replace_once(body, line, "\n".join([line, *addition]))
    # Scatter in two passes. Only 16 KiB of threadgroup memory is needed.
    start = body.index("    for (uint r = tiitg/8; r < count; r += 16)")
    end = body.index("\n    }", start) + 6
    scatter = body[start:end]
    first = replace_once(scatter, "r < count", "r < min(count,64u)")
    second = replace_once(scatter, "r < count", "r < count-64")
    second = replace_once(second, "ids[offset + r]", "ids[offset + 64 + r]")
    store = "\n".join(
        f"        if (count > {16 * i}) sum{i}.store(out{i - 4});" for i in extra
    )
    barrier = "        threadgroup_barrier(mem_flags::mem_threadgroup);"
    return replace_once(
        body,
        scatter,
        "\n".join(
            [
                first,
                "    if (count > 64) {",
                barrier,
                store,
                barrier,
                indent(second, "    "),
                "    }",
            ]
        ),
    )


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = replay(raw, "fused")
    if mode != "fused":
        shader = src[MATMUL]
        start = shader.index("kernel void kernel_mp_expert_pair(")
        end = shader.index("typedef decltype(kernel_mp_expert_pair", start)
        src[MATMUL] = (
            shader[:start] + extend(shader[start:end], int(mode[4:])) + shader[end:]
        )
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
