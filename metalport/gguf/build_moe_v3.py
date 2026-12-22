"""Build the second prefill backend and an isolated wide expert backend on b13044."""

from pathlib import Path
from textwrap import indent

from . import build_prefill_v2 as previous
from .build_moe import (
    HASHES as ROUTE_HASHES,
    build_variants,
    replace_once,
    route_source,
)

HASHES = {**previous.HASHES, **ROUTE_HASHES}
HEADER = "ggml-metal-impl.h"
MAP = "kernels/mul_mm.metal"

# Both dispatches must agree. Keep the original 32-row allocation and grid
# upper bounds, since ceil(n/64) <= ceil(n/32) for every individual expert.
DISPATCH = """        const bool wide = props_dev->has_tensor && props_dev->max_theadgroup_memory_size >= 16384 &&
                ne21 >= 256 && ne00 >= 512 && ne00 % 256 == 0 && nb10 == sizeof(float) &&
                ((bid_src1.offs | nb11 | nb12) & 15) == 0 &&
                op->src[1]->type == GGML_TYPE_F32 && ggml_prec_get_src(op, 1) != GGML_PREC_F32 &&
                (op->src[0]->type == GGML_TYPE_IQ4_XS || op->src[0]->type == GGML_TYPE_Q4_K);
        const int32_t tile_width = wide ? 64 : 32;

"""


def dispatch(host):
    start = host.index(
        "        {\n            ggml_metal_kargs_mul_mm_id_map0 args = {"
    )
    middle = host.index("            ggml_metal_kargs_mul_mm_id args = {", start)
    end = host.index(
        "auto pipeline = ggml_metal_library_get_pipeline_mul_mv_id(", middle
    )
    routing = replace_once(
        host[start:middle],
        "                nb21,\n",
        "                nb21, tile_width,\n",
    )
    multiply = replace_once(
        host[middle:end],
        "/*.r3    =*/ r3,",
        "/*.r3    =*/ r3,\n                tile_width,",
    )
    multiply = replace_once(
        multiply,
        "const size_t smem = pipeline.smem;",
        "const size_t smem = wide ? 64*64*sizeof(float) : pipeline.smem;",
    )
    return host[:start] + DISPATCH + routing + multiply + host[end:]


def patch_sources(original, mode):
    sources = previous.patch_sources(original, "optimized")
    if mode == "optimized":
        return sources
    if mode not in ("moe", "diagnostic"):
        raise ValueError(mode)

    for struct in ("mul_mm_id_map0", "mul_mm_id"):
        end = "} ggml_metal_kargs_" + struct + ";"
        sources[HEADER] = replace_once(
            sources[HEADER], end, "    int32_t tile_width;\n" + end
        )
    host = previous.first.HOST
    sources[host] = dispatch(sources[host])

    mapping = sources[MAP]
    start = mapping.index("{", mapping.index("kernel void kernel_mul_mm_id_map0(")) + 1
    histogram = route_source("wide")
    sources[MAP] = (
        mapping[:start]
        + "\n    if (args.tile_width == 64) {\n"
        + indent(histogram, "    ")
        + "        return;\n    }"
        + mapping[start:]
    )
    shader = sources[previous.MATMUL]
    pos = shader.index(
        "    constexpr int NR0 = 64;",
        shader.index("kernel void kernel_mul_mm_id_tensor("),
    )
    tiles = Path(__file__).with_name("expert_tiles.metal").read_text()
    sources[previous.MATMUL] = shader[:pos] + indent(tiles, "    ") + shader[pos:]
    if mode == "diagnostic":
        context = previous.first.CONTEXT
        sources[context] = previous.first.instrument(sources[context])
    return sources


if __name__ == "__main__":
    build_variants(("optimized", "moe", "diagnostic"), HASHES, patch_sources)
