"""Build exact and fast mode from source into one backend, for M1 and later on macOS 13.3 or newer.

python -m validation.gguf.build_modes --source LLAMA_CPP_b13044 --release OFFICIAL_b13044 --out BACKEND

Both modes: t_m2_decode's lossless changes for one-token graphs, t_m2_prompt's prompt kernels from 384 tokens on, t_muse's repair of the
allocation for wide rows, and t_muse_rows' smaller tiles for checks of 9 to 16 rows (M2 with macOS 15 only, in both modes). The first two were measured on an M2 only and are on by themselves only there, in exact mode only on macOS 15, where the
score bits were compared. Otherwise the worker's first line has a notice. All four keep the score bits of
stock's kernel for the same number of rows. So does t_muse_prompt's pair_walk for Q4_K products of 512 tokens or more: only with a matrix unit, by
itself only on macOS 26, MP_PAIR_WALK=0 or 1 decides elsewhere.
exact: these on t_exact_prompt:exactAllRelease. Checks of 2 to 8 drafted rows also send Q4_K products through the one-row kernels. Drafting then has
the score bits of direct generation if every weight is Q4_K, Q5_K, Q6_K, Q8_0, BF16 or F32: shown for lookup on Qwen3.5 Q4_K_M on an M2.
Not covered: other formats (IQ2_XXS, Q2_K and more), more than 8 rows, and Q4_K where the M2 parts are off. These take the few-row matrix kernels
and get other bits: seen with the 2-bit Muse file, which is mostly IQ2_XXS (same tokens, other scores). The worker generates directly there.
fast: these on t_decode_release:fastTileChain, or on t_fast_streams:rows16 with --fast rows16, which has no quality test yet. Also:
  draft checks of 2 rows or more use llama.cpp's few-row matrix kernels, so scores differ from direct generation there. With MP_M2_UNIT=1 and
  without a matrix unit, Q4_K files whose blocks have one scale, such as Muse's, take t_m4_checks' faster kernels for them. MP_M2_NO=CHECKS: off;
  in the same two cases, attention of 4 to 19 rows over 512 stored tokens or more takes t_attn_few's kernels. MP_M2_NO=ATTN: off;
  Files of that kind also get their weights in 132 instead of 144 bytes for a block, see t_compact. MP_M2_NO=COMPACT: off;
  only with --ranked, the ranked output head: direct requests without an audit get the exact best token, by statistics and not by proof, and
  estimates for the rest. Off until it passes a test with repeated requests. Some requests on an M2 take 1.6 times as long (0.8B, 65 prompt
  tokens). That was seen with and without the ranked head, and its cause is not known.
  only with --pair, the CPU's matrix unit computes 17 to 23% of the rows of large products in prompts, beside the GPU. Tests on an M2 have to show
  that it is worth its CPU power. MP_M2_NO=PAIR turns it off.
  only with --pieces MODELS, long Muse prompts on Macs without a matrix unit and with macOS 26: t_muse_halves' pieces of 1,024 tokens, whose
  feed-forward rows go mostly to the Neural Engine. MODELS holds its Core ML models, with those of the M5 in the folder m5, and becomes fast/share. The engine then turns the
  M2 parts on as well. MP_HALVES=0 keeps the prompt in one piece. Measured on an M4 Max with 32 GPU cores only, which the shares of the two chips are made for.
Exact mode does not contain that code. MP_M2_UNIT=1 turns the M2 parts on elsewhere for a test. With a matrix unit (M5 and later) the prompt
kernels and the few-row route of fast mode stay off even then. Both modes get the same worker and the same libllama.
Fast mode's older extra kernels need the matrix unit and stay off without it.
"""
import argparse
from argparse import Namespace
from functools import partial
from pathlib import Path
import shutil
import tempfile

from metalport.gguf import backend, build_moe, engine, modes
from . import build_replay_prune
from . import build_t_decode_release as release_build
from . import build_t_exact_prompt as exact_build
from . import build_t_fast_streams as streams_build
from . import build_t_m2_decode as one_token
from . import build_t_attn_few as few_attention
from . import build_t_compact as compact
from . import build_t_m4_checks as cheap_checks
from . import build_t_m2_prompt as long_prompt
from . import build_t_muse as muse
from . import build_t_muse_prompt as long_pairs
from . import build_t_mix_rows as mix_rows
from . import build_t_chain_free as chain_free
from . import build_t_muse_rows as wide_checks

FAST = {"fastTileChain": release_build, "rows16": streams_build, "rows16Audit": streams_build}

EXACT = "exactAllRelease"


def hashes(mode):
    """The pinned source files of one mode."""
    return {**(exact_build if mode == EXACT else FAST[mode]).HASHES, **wide_checks.HASHES}


def shared(src, pair=False):
    """What both modes get. It keeps every score bit. pair, for fast mode only: the CPU computes some rows of long prompts."""
    return chain_free.apply(mix_rows.apply(long_pairs.pair_walk(wide_checks.rows16(muse.repair(long_prompt.prompt(one_token.lossless(src), pair))))))


def patch_sources(raw, mode, ranked=False, pair=False, pieces=False):
    """The Metal sources of one mode, as build() compiles them."""
    if mode == EXACT:
        from . import build_t_kernel_count as kernel_count, build_t_prompt_front as prompt_front
        return kernel_count.apply(prompt_front.apply(one_token.checked_macos(long_prompt.one_row_q4(shared({**raw, **exact_build.patch_sources(raw, mode)})))))
    if mode not in FAST:
        raise ValueError(mode)
    if pieces:
        from . import build_t_muse_halves as halves         # it starts from this function
        from . import build_t_draft_conv as draft_conv, build_t_first as first, build_t_m2_together as together, build_t_m4_half as m4_half, build_t_unit_norms as unit_norms, build_t_unit_rows as unit_rows, build_t_unit_share as unit_share, build_t_qwen4_check as qwen4_check, build_t_qwen4_experts as qwen4_experts, build_t_qwen4_read as qwen4_read, build_t_qwen4_pieces as qwen4_pieces, build_t_prompt_front as prompt_front, build_t_delta_half as delta_half, build_t_kernel_count as kernel_count
        src = draft_conv.apply(halves.patch_sources(raw, halves.MODE))
        src = qwen4_read.apply(qwen4_experts.apply(qwen4_check.apply(together.apply(unit_norms.apply(unit_share.apply(m4_half.apply(unit_rows.apply(src))))))))          # most of it is for the M5
        return kernel_count.apply(first.apply(qwen4_pieces.metal(delta_half.apply(prompt_front.apply(src)))))
    src = shared({**raw, **FAST[mode].patch_sources(raw, mode)}, pair)
    return compact.apply(few_attention.apply(cheap_checks.checks(long_prompt.few_rows(one_token.rank(src, False) if ranked else src))))


def build(source, release, out, fast="fastTileChain", ranked=False, pair=False, pieces=None):
    from . import build_t_first as first, build_t_muse_halves as halves, build_t_tree as tree, build_t_qwen4_draft as qwen4_draft, build_t_qwen4_graphs as qwen4_graphs, build_t_cache_page as cache_page, build_t_qwen4_pieces as qwen4_pieces
    source, release, out = (Path(p).resolve() for p in (source, release, out))
    if fast not in FAST or any(out.is_relative_to(p) for p in (source, release)):
        raise ValueError("Use a known fast build and a separate output directory")
    if pieces is not None:
        pieces = Path(pieces).resolve()
        if fast != halves.BASE or ranked or pair or not first.complete(pieces):
            raise ValueError("--pieces needs all Core ML models, also those for short prompts and the M5, and no other fast option")
    backend.check_binary(release, stock=True)
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        tmp = Path(tmp)
        bases = {}
        for mode in (EXACT, fast):
            args = Namespace(source=source, release=release, out=tmp / ("metal-" + mode))
            mine = pieces is not None and mode == fast
            build_moe.build(args, [mode], {**hashes(mode), **(halves.HASHES if mine else {})}, partial(patch_sources, ranked=ranked, pair=pair, pieces=mine))
            bases[mode] = tmp / ("base-" + mode)
            bases[mode].mkdir()
            shutil.move(args.out / mode, bases[mode] / "packed")
            shutil.rmtree(args.out)
        # One libllama for both: draft updates without output. It is built on a folder with a changed Metal library.
        build_replay_prune.build(source, bases[fast] / "packed", tmp / "replay", more=cache_page.joined({**(qwen4_pieces.sources({**halves.sources(), **tree.sources(), **qwen4_draft.sources()}) if pieces else {}), **qwen4_graphs.sources()}))
        made = {}
        for mode, base in bases.items():
            shutil.copy2(tmp / "replay/runtime" / build_replay_prune.LIB, base / "packed" / build_replay_prune.LIB)
            engine.build_engine(source, base)          # gives a valid manifest, then the final worker replaces it
            one_token.build_worker(source, base, tmp / mode)
            made[mode] = tmp / mode / "packed"
        if pieces:
            shutil.copytree(pieces, made[fast] / "share")
        modes.install(made[EXACT], made[fast], out, stock=release)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in ("source", "release", "out"):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--fast", choices=FAST, default="fastTileChain")
    p.add_argument("--ranked", action="store_true", help="fast mode with the ranked output head, for tests")
    p.add_argument("--pair", action="store_true", help="fast mode with a part of long prompts on the CPU, for tests on an M2")
    p.add_argument("--pieces", type=Path, metavar="MODELS", help="fast mode with the Neural Engine for long Muse prompts, for tests on an M4 Max or M5")
    a = p.parse_args()
    print(build(a.source, a.release, a.out, a.fast, a.ranked, a.pair, a.pieces))
