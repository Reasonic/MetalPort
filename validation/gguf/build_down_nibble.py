"""Reuse each Q4_K word for both weighted halves of the compact down projection."""
from . import build_proof
from .build_moe import build_variants, replace_once
from .build_prefill_v2 import MATMUL
from .build_short_q6 import HASHES

MODES = ("control", "downNibble")
START = "kernel void kernel_mp_compact_down("
LOOP = "        for (int k = 0; k < args.ne00; k += 32) {"
READ = "                const device uint * words = (const device uint *)(p->qs + 32*(group/2) + 16*(tiitg%2));"
CACHE = """                if ((group & 1) == 0) {
                    const device uint * next_pair = (const device uint *)(p->qs + 32*(group/2) + 16*(tiitg%2));
                    words = uint4(next_pair[0], next_pair[1], next_pair[2], next_pair[3]);
                }"""


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = build_proof.patch_sources(raw, "control")
    if mode == "downNibble":
        shader = src[MATMUL]
        start = shader.index(START)
        end = shader.index("\n}", start)
        body = shader[start:end]
        if "const int group = k/32%8;" not in body or "p->d / 16.h" not in body:
            raise ValueError("Unknown Q4_K group encoding")
        body = replace_once(body, LOOP, "        uint4 words = uint4(0u);\n"+LOOP)
        body = replace_once(body, READ, CACHE)
        src[MATMUL] = shader[:start]+body+shader[end:]
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
