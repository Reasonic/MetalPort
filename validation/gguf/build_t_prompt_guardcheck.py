"""Diagnosis only: the schedule check of build_t_prompt_order on build_t_prompt_guard (corrected ring, guarded order), plus the ring itself.

guardExact, guardTile, guardHead, guardFast: no fault. The ring is 1 MB instead of 64, so it wraps all the time.
guardBreakRing: the ring never wraps, which must be reported. (The old condition fails only when the ring is exactly full, too rare here.)
Every staged write is compared with the end of the buffer and with the bytes staged since the last wait.
"""
import hashlib
from pathlib import Path

from . import build_t_prompt_guard as guard
from . import build_t_prompt_order as order
from .build_moe import build_variants, replace_once
from .build_t_cycle_chain import CONTEXT

SHAS = {"build_t_prompt_guard.py": "4c1b9635a219", "build_t_prompt_order.py": "39a48ee4831b"}
for name, sha in SHAS.items():
    if hashlib.sha256(Path(__file__).with_name(name).read_bytes()).hexdigest()[:12] != sha:
        raise ImportError(name + " changed")
HASHES = {**guard.HASHES, **order.HASHES}
PARENTS = {"guardExact": "finalExactChain", "guardTile": "finalTileChain", "guardHead": "finalHeadChain", "guardFast": "fastTileChain",
           "guardBreakRing": "finalExactChain"}
MODES = tuple(PARENTS)
MARK = "    memcpy((char *) mp_chain.stage.contents + at, data, size);\n"
CHECK = """    static size_t begins[4096], ends[4096]; static int live = 0;   // staged since the last wait
    static long writes = 0, wraps = 0;
    if (mp_chain.since == 0) live = 0;
    wraps += at == 0 && writes > 0;
    if (++writes % 2000 == 1) fprintf(stderr, "MPPROOF ring writes %ld wraps %ld\\n", writes, wraps);
    if (at + size > MP_CHAIN_STAGE) { fprintf(stderr, "MPPROOF BAD cpu ring write ends %zu bytes behind the buffer\\n", at + size - MP_CHAIN_STAGE); mp_chain.head = 0; return mp_chain_keep(data, size); }
    for (int i = 0; i < live; ++i) if (at < ends[i] && begins[i] < at + size) { fprintf(stderr, "MPPROOF BAD cpu ring write over bytes still in flight\\n"); break; }
    if (live < 4096) { begins[live] = at; ends[live++] = at + size; } else fprintf(stderr, "MPPROOF BAD cpu ring list is full\\n");
"""


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = order.apply(guard.patch_sources(raw, PARENTS[mode]))
    text = replace_once(src[CONTEXT], MARK, CHECK + MARK)
    text = replace_once(text, "#define MP_CHAIN_STAGE (64u << 20)", "#define MP_CHAIN_STAGE (1u << 20)")
    if mode == "guardBreakRing":
        text = replace_once(text, "    if (wrap) mp_chain.head = 0;\n", "    (void) wrap;\n")
    src[CONTEXT] = text
    return src


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
