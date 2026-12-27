"""Experimental grid order for fused gate/up products, including ragged tails."""

from .build_moe import build_variants, replace_once
from .build_prefill import HOST
from .build_prefill_v2 import MATMUL
from .build_short_q6 import HASHES

# Each working set covers a few route descriptors and several output tiles.
# The route dimension changes fastest inside it. Columns change fastest
# between sets, completing the useful work for neighboring experts together.
BANDS = {
    "routes4cols4": (4, 4),
    "routes8cols4": (8, 4),
    "routes4cols8": (4, 8),
    "routes16cols2": (16, 2),
}
MODES = ("control", *BANDS)
LAUNCH = "ggml_metal_encoder_dispatch_threadgroups(enc, max_tiles, (ne01+31)/32, 1, 128, 1, 1);"


def apply(src, mode):
    if mode == "control":
        return src
    if mode not in BANDS:
        raise ValueError(mode)
    height, width = BANDS[mode]
    # Use x for the within-set coordinate, y for the output-column band
    # and z for the descriptor band. Keep the original 128 threads.
    launch = (
        f"ggml_metal_encoder_dispatch_threadgroups(enc, {height * width}, "
        f"((ne01-1)/{32 * width})+1, ((max_tiles-1)/{height})+1, 128, 1, 1);"
    )
    shader = src[MATMUL]
    start = shader.index("kernel void kernel_mp_expert_pair(")
    end = shader.index("\n}", start)
    body = shader[start:end]
    if body.count("tgpig.x") != 2 or body.count("tgpig.y") != 1 or "tgpig.z" in body:
        raise ValueError("Unexpected expert tile layout")
    body = body.replace("tgpig.x", "route_tile").replace("tgpig.y", "out_tile")
    body = replace_once(
        body,
        "    if (route_tile >= routes[0]) return;",
        f"""    const uint route_tile = tgpig.z * {height}u + tgpig.x % {height}u;
    const uint out_tile = tgpig.y * {width}u + tgpig.x / {height}u;
    if (route_tile >= routes[0] || out_tile > uint(args.ne0 - 1)/32u) return;""",
    )
    src[HOST] = replace_once(src[HOST], LAUNCH, launch)
    src[MATMUL] = shader[:start] + body + shader[end:]
    return src


def patch_sources(raw, mode):
    from .build_engine import shared_sources

    return apply(shared_sources(raw, "q5four"), mode)


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
