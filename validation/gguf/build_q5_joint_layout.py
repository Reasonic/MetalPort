"""Share the same losslessly rearranged Q5_K matrix between prompt and verification."""

from . import build_q5_planes as planes, build_q5_tiles as tiles
from .build_moe import replace_once, build_variants
from .build_prefill import HOST
from .build_prefill_v2 import MATMUL
from .build_decode_rows import MV
from .build_q5_planes import HASHES

MODES = (
    "control",
    *(
        f"joint5_{span}_{order}_{pitch}_{mapping}"
        for span in (32, 64, 128)
        for order in ("k", "row")
        for pitch in (64, 72, 80, 96)
        for mapping in ("normal", "stripe", "band")
    ),
)

# The batch dimension is singleton for every eligible dispatch. Its unused
# stride carries the private layout marker. Never alter logical dimensions.
HOST_PACK = """
            if (ggml_is_matrix(op->src[0]) && ggml_is_matrix(op->src[1]) &&
                ggml_is_contiguous(op->src[0]) && ggml_is_contiguous(op) &&
                ne00%256==0 && ne12==1 && ne13==1) {
                auto packed=mp_q5_cache(op->src[0]);
                if (packed.metal) {
                    auto plane_args=args;
                    plane_args.nb03=UINT64_MAX;
                    ggml_metal_encoder_set_bytes(enc,&plane_args,sizeof(plane_args),0);
                    ggml_metal_encoder_set_buffer(enc,packed,1);
                    if (std::getenv("MP_TRACE_VERIFY"))
                        std::fprintf(stderr,"MP_PANEL5 %d %d %d\\n",ne00,ne01,ne11);
                }
            }
"""
PROMPT = """
                const device uint8_t * meta=(const device uint8_t *)p;
                if (args.nb03==~ulong(0)) {
                    const ulong id=@INDEX@;
                    const ulong blocks=ulong(M)*(K/256);
                    const int off=(k%256)/2+offset;
                    const device uint8_t * raw=(const device uint8_t *)srcA;
                    meta=raw+16*id;
                    low=(const device uint *)(raw+(48+off/@SPAN@*@SPAN@)*blocks+id*@SPAN@+off%@SPAN@);
                    high=(const device uint *)(raw+16*blocks+32*id+offset);
                }
"""


def patch_sources(raw, mode, *, schedule="reorder4", large_only=False):
    if mode == "pitch128":
        return tiles.patch_sources(raw, mode)
    if mode not in MODES:
        raise ValueError(mode)
    if mode == "control":
        return planes.patch_sources(raw, "control")
    _, span, order, pitch, mapping = mode.split("_")
    src = planes.patch_sources(raw, f"split{span}_{schedule}")
    tiles.apply(src, "pitch128", large_only=large_only)
    if order == "k":
        key = planes.planes.OBJC
        obj = src[key]
        # Sequential reads of GGUF blocks. Scatter each region by K then row.
        i = obj.index("        memcpy(dst+16*i,block,16);")
        j = obj.index("    e->source=t->data;", i)
        body = (
            obj[i:j]
            .replace("16*i", "16*dest")
            .replace("32*i", "32*dest")
            .replace("+i*", "+dest*")
        )
        src[key] = (
            obj[:i]
            + """        const size_t nb=t->ne[0]/256;
        const size_t dest=(i%nb)*t->ne[1]+i/nb;
"""
            + body
            + obj[j:]
        )
        src[MV] = replace_once(
            src[MV], "ulong(first_row+row)*nb+i;", "ulong(i)*args.ne01+first_row+row;"
        )
    h = src[HOST]
    i = h.index(
        "        if (paired &&", h.index("const bool paired = props_dev->has_tensor")
    )
    j = h.index("        const size_t smem = paired ?", i)
    body = h[i:j].replace("72*128*sizeof", pitch + "*128*sizeof")
    marker = "            ggml_metal_encoder_set_threadgroup_memory_size("
    src[HOST] = h[:i] + replace_once(body, marker, HOST_PACK + marker) + h[j:]
    shader = src[MATMUL]
    i = shader.index("    // Normal b13044 launches")
    j = shader.index("    // Two adjacent Q5_K groups", i)
    body = shader[i:j].replace("pitch=72", "pitch=" + pitch)
    index = "ulong(k/256)*M+r" if order == "k" else "ulong(r)*(K/256)+k/256"
    mark = "                SA_4x4 tiles[2];"
    body = replace_once(
        body, mark, PROMPT.replace("@INDEX@", index).replace("@SPAN@", span) + mark
    )
    body = (
        body.replace("p->scales", "meta+4")
        .replace("p->dmin", "((const device half *)meta)[1]")
        .replace("p->d", "((const device half *)meta)[0]")
    )
    if mapping == "stripe":
        body = body.replace("tiitg/2", "tiitg%128").replace("tiitg%2", "tiitg/128")
    if mapping == "band":
        body = body.replace(
            "        const int n=min(tokens,N-token);",
            tiles.ORDER + "\n        const int n=min(tokens,N-token);",
        )
    src[MATMUL] = shader[:i] + body + shader[j:]
    return src


if __name__ == "__main__":
    build_variants((*MODES, "pitch128"), HASHES, patch_sources)
