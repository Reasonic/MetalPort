"""Freeze A: Metal library and worker of the final builds, in one file.

finalExactChain: exact design. finalTileChain, finalHeadChain (greedy picking only), fastTileChain, fastHeadChain: NOT bit-exact.
Library: build_t_decode_fixed2 (the builds of the same name with a repaired ring for draft inputs) + prompt's guard, which keeps
  llama.cpp's own node order for every graph that is not Qwen4's.
Worker: cycle's queued drafts, the vector token pick and expert's 4,096-token prompt pieces (chainsafe). The large pieces are used for
  qwen4exp only, every other architecture keeps engine.cpp's own pieces. No setting is needed: T_CYCLE unset means all parts.
place(rental) builds both into one folder with the usual name, so build:mode is all a job needs.
"""
import hashlib
from pathlib import Path

from . import build_draft_gate as gate
from . import build_t_decode_fixed2 as fixed
from . import build_t_expert_chain as worker
from .build_moe import build_variants, replace_once
from .build_t_prompt_guard import COMMON, guard

# Staging names a build after this file only, so a change below it must change it.
PARENTS_SHA = "2c23518002c9"
USED = ("build_t_decode_fixed2.py", "build_t_prompt_guard.py", "build_t_expert_chain.py", "build_t_expert_worker.py",
        "build_t_cycle_worker.py", "t_cycle_plugin.h", "build_t_decode_worker.py", "t_decode_pick.h")


def digest():
    return hashlib.sha256(b"".join(Path(__file__).with_name(f).read_bytes() for f in USED)).hexdigest()[:12]


if PARENTS_SHA != digest():
    raise ImportError("A parent builder changed: update PARENTS_SHA")

HASHES, MODES = fixed.HASHES, fixed.MODES


def patch_sources(raw, mode):
    if mode not in MODES:
        raise ValueError(mode)
    src = fixed.patch_sources(raw, mode)
    src[COMMON] = guard(src[COMMON])
    return src


def worker_sources():
    cpp, header = worker.sources("chainsafe")
    header = replace_once(header, "        replay(ids,pos,n);\n", "        if (rows) replay_rows(ids,pos,n);\n        else replay(ids,pos,n);\n")
    cpp = replace_once(cpp, "        cp.n_ubatch = 4096;\n", '        cp.n_ubatch = arch == "qwen4exp" ? 4096 : 2048;\n')
    cpp = replace_once(cpp, "keep=rows ? rows+1 : 0;\n", 'keep=rows ? rows+1 : 0;\n    const bool large = arch == "qwen4exp";\n')
    cpp = replace_once(cpp, "            p=std::min(end,p+(whole ? 4096 : 2048));\n", "            p=std::min(end,p+(large && !whole ? 2048 : 4096));\n")
    return replace_once(cpp, "        if (j+1<int(ends.size()) && ", "        if (large && j+1<int(ends.size()) && "), header


def build_worker(source, base, dest):
    text, keep = worker_sources(), gate.sources
    gate.sources = lambda _: text   # same compile and manifest steps
    try:
        gate.build(source, base, dest, "release")
    finally:
        gate.sources = keep


def place(rental, mode):
    name = f"build-{mode}-{hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:8]}"
    dest, lib = rental.root / name, rental.root / (name + "-library")
    if not dest.exists():
        if not lib.exists():
            plain = rental.root / f"build-{mode}"
            if plain.exists():
                plain.rename(rental.root / f"build-{mode}-before-{name[-8:]}")
            rental.stage(Path(__file__).stem.removeprefix("build_"), mode).rename(lib)
        build_worker(rental.root / "src", lib, dest)
    return dest


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
