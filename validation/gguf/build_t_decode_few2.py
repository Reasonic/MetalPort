"""build_t_decode_few, second step: 256 inputs per round and up to 1,023 rows. Exact.

A tile of 8 outputs waits for its weights once per round, and there is nothing else to do meanwhile. Rounds of 256 inputs (4 KB of
threadgroup memory, four blocks per lane at once) wait a quarter as often as rounds of 64. Slices are still added in input order.
Same modes as build_t_decode_few.
"""
import hashlib
from pathlib import Path

from . import build_draft_gate as gate
from . import build_t_decode_few as few
from . import build_t_decode_quick as quick
from . import build_t_decode_release as release
from .build_moe import build_variants, replace_once

FEW_SHA = "61e97db577de"
if hashlib.sha256(Path(few.__file__).read_bytes()).hexdigest()[:12] != FEW_SHA:
    raise ImportError("Parent builder changed: update FEW_SHA")
MODES, HASHES, TENSOR, HOST = few.MODES, few.HASHES, few.TENSOR, few.HOST

OLD_ROUND = """        const int at = k/16 + me%4;
        SA_4x4 part;
        unpack(row + at/nl, short(at%nl), part);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ((threadgroup SA_4x4 *)sa)[me] = part;
"""
NEW_ROUND = """        SA_4x4 part[4];
        FOR_UNROLL (int j = 0; j < 4; ++j) {
            const int at = k/16 + 4*j + me%4;
            unpack(row + at/nl, short(at%nl), part[j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        FOR_UNROLL (int j = 0; j < 4; ++j) ((threadgroup SA_4x4 *)sa)[(me/4)*16 + 4*j + me%4] = part[j];
"""


def patch_sources(raw, mode):
    result = few.patch_sources(raw, mode)
    text = replace_once(result[TENSOR], "constexpr int R = 8, T = 32, KS = 64;", "constexpr int R = 8, T = 32, KS = 256;")
    result[TENSOR] = replace_once(text, OLD_ROUND, NEW_ROUND)
    host = replace_once(result[HOST], "x->ne[1] < 17 || x->ne[1] > 255 ||", "x->ne[1] < 17 || x->ne[1] > 1023 ||")
    host = replace_once(host, "!ggml_is_contiguous(op) || w->ne[0] % 64 || w->ne[0] < 256", "!ggml_is_contiguous(op) || w->ne[0] % 256 || w->ne[0] < 256")
    result[HOST] = replace_once(host, "    ggml_metal_encoder_set_threadgroup_memory_size(enc, 1024, 0);\n    ggml_metal_encoder_dispatch_threadgroups(enc, (args.N + 31)/32",
                                "    ggml_metal_encoder_set_threadgroup_memory_size(enc, 4096, 0);\n    ggml_metal_encoder_dispatch_threadgroups(enc, (args.N + 31)/32")
    return result


def place(rental, mode):
    """The library once per base, then the release worker or the quick one."""
    name, kind = few.split(mode)
    stage = name if kind == "Quick" else mode
    tag = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()[:8]
    lib = rental.root / f"build-{stage}-{tag}-library"
    if not lib.exists():
        rental.stage(Path(__file__).stem.removeprefix("build_"), stage).rename(lib)
    dest = rental.root / f"build-{mode}-{tag}-own"
    if not dest.exists():
        if kind == "Quick":
            text, keep = quick.worker_sources((rental.root / "src").resolve()), gate.sources
            gate.sources = lambda _: text
            try:
                gate.build(rental.root / "src", lib, dest, mode)
            finally:
                gate.sources = keep
        else:
            release.build_worker(rental.root / "src", lib, dest)
    return dest


if __name__ == "__main__":
    build_variants(MODES, HASHES, patch_sources)
