"""Reclaim idle sparse-attention exchange slots as each merge stage retires."""
from . import build_proof
from .build_prefill import VEC
from .build_moe import build_variants, replace_once
from .build_short_q6 import HASHES

MODES = ("control", "sparseMergeTail")
BARRIER = "threadgroup_barrier(mem_flags::mem_threadgroup);"


def transform(shader):
    start = shader.index("// Reuse the same slots for each four-head slice.")
    loop = shader.index("                for (short r = NSG/2;", start)
    end = shader.index("                if (sgitg == 0) {", loop)
    old = shader[loop:end]
    marker = "                    FOR_UNROLL (short offset = 0; offset < Q; offset += slice) {"
    if old.count(BARRIER) != 2 or old.count("u < slice") != 2 or old.count("*slice + u") != 2:
        raise ValueError("Unexpected sparse merge")
    # Use the existing four-head body for the first stage. Once two
    # senders retire, their slots accommodate both halves of the last
    # sender. There is no scratch consumer after the final receiver.
    stage = old[old.index(marker):old.rindex("                }")]
    wide = replace_once(stage, marker, "                    {\n                        constexpr short offset = 0;")
    wide = wide.replace("*slice + u", "*8 + u").replace("u < slice", "u < 8")
    cut = wide.rindex("                        " + BARRIER)
    wide = wide[:cut] + wide[cut:].replace("                        " + BARRIER + "\n", "", 1)
    first = "                if (NSG == 4) {\n                    constexpr short r = 2;\n"
    last = "                    {\n                    constexpr short r = 1;\n"
    block = first + stage + last + wide + "                    }\n                } else {\n" + old
    return shader[:loop] + block + "                }\n" + shader[end:]


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = build_proof.patch_sources(raw, "control")
    if mode == "sparseMergeTail":
        src[VEC] = transform(src[VEC])
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
