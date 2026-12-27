"""Check tensor outputs and time Metal schedules in alternating order."""

import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from statistics import median
import subprocess
import tempfile
from .build_recurrent_v13 import MODES as DELTA
from .build_experts_v14 import MODES as EXPERTS
from .build_dense_v16 import MODES as DENSE
from .build_attention_v17 import MODES as ATTENTION
from .build_moe import LIBRARY
from .build_streams_v15 import MODES as STREAMS
from .check_prefill import parse_results, PAIR_CASES, PAIR_SIDE
from .check_sparse import run_probe
from .projection_checks import SLENDER, PANELS, check_projection_dispatch

ORDERED_BLOCKS = {"ordered-block", "verify-experts", "verify-down", "joint-experts"}
BLOCK_SUITES = ORDERED_BLOCKS | {"expert-block"}

SHORT = {"delta", "below", "strided", "odd", "small", "channel", "decode"}
LONG = {"long", "short", "boundary", "odd_strided"}


def check_teams(mode, log):
    from .build_verify_teams import MODES

    if mode not in MODES:
        raise ValueError("Unknown verification schedule")
    actual = Counter(line for line in log.splitlines() if "MP_Q6_TARGET " in line)
    expected = {
        f"MP_Q6_TARGET {k} {m} {n} 0": 81
        for k, m, n in ((2048, 248320, 4), (1024, 8192, 4), (1024, 8192, 8))
    }
    if actual != expected:
        raise ValueError(f"Incomplete full-vocabulary coverage {actual}")
    for prefix, kernel in (("q5", "q5_K_f32_team"), ("q6", "q6_K_f32_tokens_team")):
        if mode.startswith(prefix) != ("loaded kernel_mul_mv_" + kernel + "_" in log):
            raise ValueError("Unexpected active Metal pipeline for " + mode)


def results(suite, binary, first):
    if suite == "mixed-projection":
        names = {"query", "kv", "gate", "unequal", "both", "short", "tail", "distinct"}
        extra = {key + "_left" for key in names}
        return parse_results(first.stdout.decode(), names | extra, extra)
    if suite == "shared8-batch":
        return parse_results(
            first.stdout.decode(), {"narrow", "full", "short", "eight", "deep"}
        )
    if suite == "shared8":
        names = {
            "narrow",
            "full",
            "unaligned",
            "eight",
            "tail",
            "independent",
            "odd",
            "three",
            "one_pack",
        }
        side = {name + "_left" for name in names}
        return parse_results(first.stdout.decode(), names | side, side)
    if suite in BLOCK_SUITES:
        cases = {
            "mixed",
            "distinct",
            "shared",
            "holes",
            "fractional",
            "narrow",
            "deep",
            "top4",
            "short",
            "down_mixed",
            "down_shared",
            "down_holes",
        }
        if suite == "joint-experts":
            cases |= {"random", "repeat", "twice", "exposed", "separate"}
        return parse_results(first.stdout.decode(), cases)
    if suite in ("expert-reuse", "short-swiglu"):
        cases = {
            "distinct",
            "mixed",
            "shared",
            "twice",
            "random",
            "holes",
            "repeat",
            "fractional",
            "odd_depth",
            "short_depth",
            "tail",
            "expanded",
            "single",
            "top4",
            "long",
        }
        if suite == "short-swiglu":
            cases |= {"visible", "geglu"}
        return parse_results(first.stdout.decode(), cases)
    if suite == "replay-conv":
        cases = {
            "history",
            "padded",
            "tail",
            "minimum",
            "short",
            "single",
            "keep",
            "raw",
            "wide",
            "batch",
        }
        side = {k + "_cache" for k in cases} | {"keep_copy"}
        return parse_results(first.stdout.decode(), cases | side, side)
    if suite == "routes":
        cases = {
            f"{kind}_{pattern}"
            for kind in ("down", "gate")
            for pattern in (
                "distinct",
                "mixed",
                "shared",
                "padded",
                "holes",
                "short",
                "single",
                "long",
                "tail",
            )
        }
        return parse_results(
            first.stdout.decode(),
            cases | {f"q5_{n}" for n in (1, 2, 3, 4, 6, 8, "tail")},
        )
    if suite == "tile-copy":
        return parse_results(
            first.stdout.decode(),
            {
                "history",
                "square",
                "tail",
                "padding",
                "batch",
                "boundary",
                "small",
                "short",
                "straight",
            },
        )
    if suite == "panels":
        return parse_results(
            first.stdout.decode(), set(PANELS) | {"partial", "wide", "below"}
        )
    if suite == "slender":
        return parse_results(first.stdout.decode(), set(SLENDER))
    if suite == "stream8":
        return parse_results(
            first.stdout.decode(),
            {"down", "narrow", "up", "gate", "tail", "long", "small", "skip"},
        )
    if suite in ("stage", "reuse8"):
        return parse_results(
            first.stdout.decode(),
            {"large", "down", "narrow", "up", "medium", "tail", "short", "unaligned"},
        )
    if suite == "q5-repeat":
        return parse_results(
            first.stdout.decode(), {"four", "eight", "eight_aligned", "four_odd"}
        )
    if suite == "verify-q5":
        return parse_results(
            first.stdout.decode(),
            {"large", "deep", "shallow", "odd_k", "eight", "tail", "three"},
        )
    if suite == "verify-depths":
        cases = {f"q6_k{k}" for k in (256, 512, 768, 1024, 1536, 2048, 4096, 8192)}
        return parse_results(first.stdout.decode(), cases | {"q6_down", "q6_narrow"})
    if suite in ("verify-q8", "verify-stripes"):
        return parse_results(
            first.stdout.decode(),
            {"small", "gate", "up", "down", "narrow", "wide", "pair", "odd", "tail"},
        )
    if suite in ("verify-batch", "verify-halves"):
        return parse_results(
            first.stdout.decode(), {"q5four", "q5deep", "q6four", "q6wide", "q6small"}
        )
    if suite == "verify-locality":
        return parse_results(
            first.stdout.decode(),
            {
                "q5four",
                "q5deep",
                "q5wide",
                "q6four",
                "q6wide",
                "q6small",
                "q6tail",
                "q5tail",
                "q5short",
                "q6one",
            },
        )
    if suite in ("verify-teams", "verify-stream"):
        return parse_results(
            first.stdout.decode(),
            {
                "q5four",
                "q6four",
                "q6small",
                "q6hidden",
                "q5tail",
                "q6tail",
                "q5short",
                "q6wide",
            },
        )
    if suite in ("k-locality", "verify-columns"):
        cases = {
            f"{name}_{n}"
            for name in ("q5", "q6", "q5_tail", "q6_tail")
            for n in (1, 2, 3, 4, 6, 8)
        }
        return parse_results(first.stdout.decode(), cases | {"vocab_4", "vocab_8"})
    if suite == "decode-rows":
        return parse_results(
            first.stdout.decode(),
            {
                "q5_large",
                "q5_mid",
                "q5_tail",
                "q6_vocab",
                "q6_short",
                "q6_tail",
                "q8_large",
                "q8_wide",
                "q8_narrow",
                "q8_small",
                "q8_tail",
            },
        )
    if suite == "shared-mv":
        cases = {
            f"{name}_{width}"
            for name in ("q5", "q6", "q8", "q8_mid", "q8_tail")
            for width in range(1, 9)
        }
        return parse_results(first.stdout.decode(), cases)
    if suite == "short-blocks":
        cases = {
            f"{name}_{width}"
            for name in ("q5", "q8", "q5_tail", "q8_tail")
            for width in (*range(1, 9), 2048)
        }
        return parse_results(first.stdout.decode(), cases)
    if suite == "replay":
        cases = {
            "fresh",
            "chunk",
            "mixed",
            "verify",
            "single",
            "full",
            "keep",
            "kda",
            "small",
        }
        return parse_results(first.stdout.decode(), cases)
    if suite in ("attention", "attention-sustained", "joint-causal"):
        from .check_sparse import parse_attention

        if suite == "joint-causal":
            check_causal(first.stderr.decode(errors="replace"))
        ncases = {"attention": 24, "attention-sustained": 4, "joint-causal": 5}
        times, hashes = parse_attention(first, ncases[suite])
        rows = {}
        for config, ms in times.items():
            nq, _, heads, _, _, _, streams = map(int, config.split()[:7])
            rows[config] = dict(
                tensor_sha256=hashes[config],
                output_floats=nq * heads * streams * 256,
                median_ms=ms,
            )
        return rows
    if suite == "q5-transfer":
        return parse_results(
            first.stdout.decode(),
            {
                "expand",
                "mid",
                "both_edges",
                "one_tail",
                "below",
                "long",
                "four",
                "eight",
                "unaligned",
                "tail",
            },
        )
    if suite == "q5-edges":
        return parse_results(
            first.stdout.decode(),
            {"full", "partial", "medium", "ragged", "minimum", "short", "small_k"},
        )
    if suite == "q5-prompt":
        return parse_results(first.stdout.decode(), {"full", "partial", "medium"})
    if suite == "dense":
        from .check_prefill import TILE_CASES

        return parse_results(first.stdout.decode(), TILE_CASES)
    if suite == "gate-tiles":
        return parse_results(
            first.stdout.decode(),
            {"project", "end", "middle", "odd", "deep", "below", "live", "live_mm"},
            {"live_mm"},
        )
    if suite == "streams":
        from .check_prefill import FUSION_CASES, SIDE_OUTPUTS

        return parse_results(
            first.stdout.decode(), FUSION_CASES | SIDE_OUTPUTS, SIDE_OUTPUTS
        )
    if suite == "joint-prompt":
        return parse_results(
            first.stdout.decode(),
            {"uniform", "skew", "boundary", "empty", "single", "visible", "short"},
        )
    if suite == "experts":
        return parse_results(first.stdout.decode(), PAIR_CASES | PAIR_SIDE, PAIR_SIDE)
    extra = subprocess.run([binary, "delta"], capture_output=True, check=True)
    return {
        **parse_results(first.stdout.decode(), LONG),
        **parse_results(extra.stdout.decode(), SHORT),
    }


def check_causal(stderr):
    expected = {
        f"MP_PROMPT_HEADS {2044 if k == 30720 else 2048} {k} 16 2 2051 1": 19
        for k in (2048, 8192, 16384, 30720, 32768)
    }
    actual = Counter(line for line in stderr.splitlines() if "MP_PROMPT_HEADS" in line)
    if actual != expected:
        raise ValueError(f"Unexpected causal prompt dispatches {actual}")


def check_q5_tiles(mode, log, *, transfer):
    from .build_projection_fan import MODES as FAN
    from .build_q5_tiles import MODES, PITCHES
    from .build_q5_transfer import MODES as CHECKS
    from .build_q5_joint_layout import MODES as JOINT5

    shapes = (
        ("1536 11008 1024", "1280 5632 2048", "1024 8256 1088", "2048 1536 6144")
        if transfer
        else (
            "2048 12288 2048",
            "2048 12288 2044",
            "2048 4096 1024",
            "1280 777 513",
            "1024 512 512",
        )
    )
    if mode.startswith("joint5_") and transfer:
        shapes += ("1024 8704 1025", "1024 4096 1536")
    counts = Counter(line for line in log.splitlines() if line.startswith("MP_EDGE "))
    expected = {} if mode == "control" else {"MP_EDGE " + shape: 13 for shape in shapes}
    if (
        mode not in JOINT5 + (CHECKS if transfer else MODES + PITCHES + FAN)
        or counts != expected
    ):
        raise ValueError(f"Wrong dense dispatches {counts}")
    if mode.startswith("joint5_"):
        packed = Counter(
            line.replace("MP_PANEL5 ", "MP_EDGE ")
            for line in log.splitlines()
            if line.startswith("MP_PANEL5 ")
        )
        if packed != expected:
            raise ValueError(f"Incomplete packed prompt coverage {packed}")
    if transfer and ("loaded kernel_mul_mv_q5_K_f32_reuse_" in log) != (
        mode != "control"
    ):
        raise ValueError("Unexpected transfer verification pipeline")


def check_joint_prompt(mode, log):
    from .build_joint_prompt import MODES

    counts = Counter(
        line for line in log.splitlines() if line.startswith("MP_COMPACT ")
    )
    expected = (
        {}
        if mode == "control"
        else {
            "MP_COMPACT 2048 512 8 2048": 2,
            "MP_COMPACT 1024 768 4 513": 1,
            "MP_COMPACT 768 512 2 256": 1,
            "MP_COMPACT 768 512 2 257": 1,
        }
    )
    if mode not in MODES or counts != expected:
        raise ValueError(f"Unexpected prompt dispatches {counts}")


def check_joint(mode, log):
    from .build_joint_experts import MODES

    actual = Counter(
        line
        for line in log.splitlines()
        if line.startswith(("MP_SHORT_GLU ", "MP_JOINT "))
    )
    expected = Counter({"MP_SHORT_GLU 2048 768 8 4": 1, "MP_SHORT_GLU 1024 512 8 4": 2})
    for width, count in [(2048, 30), (768, 1), (1024, 3)]:
        key = (
            f"MP_SHORT_GLU {width} 512 8 4"
            if mode == "control"
            else f"MP_JOINT {width} 512 {width}"
        )
        expected[key] += count
    if mode not in MODES or actual != expected:
        raise ValueError(f"Wrong joint dispatches {actual}")
    for name, active in (
        ("plan", mode in ("sorted", "striped")),
        ("joint_glu", mode != "control"),
        ("joint_down", mode != "control"),
    ):
        if ("loaded kernel_mp_" + name in log) != active:
            raise ValueError(f"Wrong pipeline {name} for {mode}")


def check_block(mode, stderr, *, uses_down=False):
    from .build_down_rows import CONFIG

    counts = Counter(line for line in stderr.splitlines() if "MP_SHORT_GLU" in line)
    expected = (
        {}
        if mode == "eight"
        else {
            "MP_SHORT_GLU 2048 512 8 4": 30,
            "MP_SHORT_GLU 768 512 8 4": 1,
            "MP_SHORT_GLU 2048 768 8 4": 1,
        }
    )
    if counts != expected or ("loaded kernel_mul_mv_id_q4_K_f32_down" in stderr) != (
        uses_down or mode in CONFIG or mode == "selected"
    ):
        raise ValueError(f"Missing pipeline or wrong block trace {counts}")


def check_glu(mode, stderr):
    from .build_short_swiglu import CONFIG
    from .build_gate_rows import CONFIG as ROWS

    if mode == "selected":
        from .build_glu_attention import GATE

        mode = GATE
    counts = Counter(line for line in stderr.splitlines() if "MP_SHORT_GLU" in line)
    expected = {}
    if mode != "eight":
        rows, batch = (CONFIG | ROWS)[mode]
        for k, m, n in [(2048, 512, 8 * 8), (768, 260, 1), (512, 258, 1)]:
            if m % (rows * batch) == 0:
                expected[f"MP_SHORT_GLU {k} {m} 8 4"] = 49 * n
    if counts != expected:
        raise ValueError(f"Unexpected gate fusion counts {counts}, expected {expected}")


def check_replay_dispatches(mode, stderr):
    observed = Counter(x for x in stderr.splitlines() if "MP_REPLAY_CONV" in x)
    expected = {
        "MP_REPLAY_CONV 8192 2048 8192": 81,
        "MP_REPLAY_CONV 1024 512 1027": 81,
        "MP_REPLAY_CONV 137 77 137": 81,
        "MP_REPLAY_CONV 64 64 64": 81,
    }
    if observed != (expected if mode == "fused" else {}):
        raise ValueError(f"Unexpected replay dispatch counts {observed}")


def screen(root, suite, rounds, *, modes_override=None):
    if rounds < 2 or rounds % 2:
        raise ValueError("Use an even number of rounds")
    if suite in BLOCK_SUITES:
        from .build_down_rows import MODES

        modes, probe, args, focus = (
            MODES,
            "expert_reuse_probe.cpp",
            ["block"],
            ("mixed", "shared", "down_mixed"),
        )
        if suite == "joint-experts":
            from .build_joint_experts import MODES

            modes, args, focus = MODES, ["joint"], ("mixed", "shared", "distinct")
        if suite == "verify-down":
            from .build_verify_down import MODES

            modes, args = MODES, ["ordered"]
        if suite == "verify-experts":
            from .build_verify_experts import MODES

            modes, args = MODES, ["ordered"]
        if suite == "ordered-block":
            modes, args = ("eight", "glu", "pair4", "plain8"), ["ordered"]
    elif suite == "short-swiglu":
        from .build_short_swiglu import MODES

        modes, probe, args, focus = (
            MODES,
            "expert_reuse_probe.cpp",
            ["swiglu"],
            ("distinct", "mixed", "shared", "fractional"),
        )
    elif suite == "expert-reuse":
        from .build_expert_banks import MODES

        modes, probe, args, focus = (
            MODES,
            "expert_reuse_probe.cpp",
            [],
            ("distinct", "mixed", "shared", "twice"),
        )
    elif suite == "replay-conv":
        from .build_replay_conv import MODES

        modes, probe, args, focus = (
            MODES,
            "replay_conv_probe.cpp",
            [],
            ("history", "padded", "tail"),
        )
    elif suite == "routes":
        from .build_verify_routes import MODES

        modes, probe, args, focus = (
            MODES,
            "route_probe.cpp",
            [],
            ("down_mixed", "gate_mixed", "q5_4", "q5_8"),
        )
    elif suite == "tile-copy":
        from .build_tiled_copy import MODES

        modes, probe, args, focus = (
            MODES,
            "tile_copy_probe.cpp",
            [],
            ("history", "square", "padding"),
        )
    elif suite == "decode-rows":
        from .build_decode_rows import MODES

        modes, probe, args, focus = (
            tuple(MODES),
            "prefill_probe.cpp",
            ["decode-rows"],
            ("q5_large", "q6_vocab", "q8_large", "q8_narrow"),
        )
    elif suite == "mixed-projection":
        from .build_mixed_projection import MODES

        modes, probe, args, focus = (
            MODES,
            "mixed_projection_probe.cpp",
            [],
            ("query", "kv", "gate", "unequal", "both"),
        )
    elif suite == "shared8-batch":
        from .build_shared_projection import MODES

        modes, probe, args, focus = (
            MODES,
            "verify_batch_probe.cpp",
            ["shared8"],
            ("narrow", "full", "short", "eight", "deep"),
        )
    elif suite == "shared8":
        from .build_shared_projection import MODES

        modes, probe, args, focus = (
            MODES,
            "shared_projection_probe.cpp",
            [],
            ("narrow", "full", "unaligned", "eight", "tail"),
        )
    elif suite == "panels":
        modes, probe, args, focus = (
            ("control", "select8"),
            "prefill_probe.cpp",
            ["panels"],
            tuple(PANELS),
        )
    elif suite == "slender":
        modes, probe, args, focus = (
            ("control", "stream64", "stream2"),
            "prefill_probe.cpp",
            ["slender"],
            tuple(SLENDER),
        )
    elif suite == "stream8":
        from .build_projection_stream import MODES

        modes, probe, args, focus = (
            MODES,
            "prefill_probe.cpp",
            ["stream8"],
            ("down", "narrow", "up", "gate", "tail", "long", "small"),
        )
    elif suite == "reuse8":
        from .build_projection_reuse import MODES

        modes, probe, args, focus = (
            MODES,
            "prefill_probe.cpp",
            ["stage"],
            ("large", "down", "narrow", "up", "medium"),
        )
    elif suite == "stage":
        from .build_projection_stage import MODES

        modes, probe, args, focus = (
            MODES,
            "prefill_probe.cpp",
            ["stage"],
            ("large", "down", "narrow", "up", "medium"),
        )
    elif suite == "q5-repeat":
        from .build_q5_transfer import MODES

        modes, probe, args, focus = (
            MODES,
            "verify_batch_probe.cpp",
            ["q5-transfer"],
            ("four", "eight", "eight_aligned", "four_odd"),
        )
    elif suite == "verify-q5":
        from .build_verify_q5 import MODES

        modes, probe, args, focus = (
            MODES,
            "verify_batch_probe.cpp",
            ["q5"],
            ("large", "deep", "shallow", "eight"),
        )
    elif suite == "verify-depths":
        from .build_verify_depths import MODES

        modes, probe, args, focus = (
            MODES,
            "verify_batch_probe.cpp",
            ["depths"],
            ("q6_k256", "q6_down", "q6_narrow"),
        )
    elif suite in ("verify-q8", "verify-stripes"):
        from .build_verify_q8 import MODES

        modes, probe, args, focus = (
            MODES,
            "verify_batch_probe.cpp",
            ["q8"],
            ("small", "gate", "up", "down", "narrow"),
        )
    elif suite in ("verify-batch", "verify-halves"):
        from .build_verify_locality import MODES

        modes, probe, args, focus = (
            MODES,
            "verify_batch_probe.cpp",
            [],
            ("q5four", "q6four"),
        )
    elif suite == "verify-locality":
        from .build_verify_locality import MODES

        modes, probe, args, focus = (
            MODES,
            "prefill_probe.cpp",
            ["locality"],
            ("q5four", "q6four"),
        )
    elif suite == "verify-stream":
        from .build_verify_stream import MODES

        modes, probe, args, focus = (
            MODES,
            "prefill_probe.cpp",
            ["teams"],
            ("q6four", "q6small", "q6wide"),
        )
    elif suite == "verify-teams":
        from .build_verify_teams import MODES

        modes, probe, args, focus = (
            MODES,
            "prefill_probe.cpp",
            ["teams"],
            ("q5four", "q6four"),
        )
    elif suite == "verify-columns":
        from .build_verify_columns import MODES

        modes, probe, args, focus = (
            MODES,
            "prefill_probe.cpp",
            ["k-locality"],
            ("q5_4", "vocab_4", "q5_8", "vocab_8"),
        )
    elif suite == "k-locality":
        from .build_k_locality import MODES

        modes, probe, args, focus = (
            MODES,
            "prefill_probe.cpp",
            ["k-locality"],
            ("q5_4", "vocab_4", "q5_8", "vocab_8"),
        )
    elif suite == "shared-mv":
        from .build_shared_mv import MODES, Q8_MODES

        modes, probe, args, focus = (
            (*MODES, *Q8_MODES[1:]),
            "prefill_probe.cpp",
            ["shared-mv"],
            ("q5_8", "q6_8", "q8_8", "q8_mid_8"),
        )
    elif suite == "short-blocks":
        from .build_short_blocks import MODES

        modes, probe, args, focus = (
            MODES,
            "prefill_probe.cpp",
            ["short-blocks"],
            ("q5_6", "q5_8", "q8_6", "q8_8"),
        )
    elif suite == "replay":
        modes, probe, args, focus = (
            ("packed", "replay", "parallel"),
            "prefill_probe.cpp",
            ["replay"],
            ("fresh", "chunk", "verify"),
        )
    elif suite == "joint-causal":
        from .build_glu_attention import MODES

        modes, probe, args, focus = MODES, "sparse_probe.cpp", ["causal"], ()
    elif suite == "attention-sustained":
        from .build_attention_index import MODES

        modes, probe, args, focus = MODES, "sparse_probe.cpp", ["timing"], ()
    elif suite == "attention":
        modes, probe, args, focus = ATTENTION, "sparse_probe.cpp", ["packed"], ()
    elif suite == "q5-transfer":
        from .build_q5_transfer import MODES

        modes, probe, args, focus = (
            MODES,
            "prefill_probe.cpp",
            ["q5-transfer"],
            ("expand", "mid", "both_edges", "long"),
        )
    elif suite == "q5-edges":
        from .build_q5_tiles import MODES

        modes, probe, args, focus = (
            MODES,
            "prefill_probe.cpp",
            ["q5-edges"],
            ("full", "partial", "medium"),
        )
    elif suite == "q5-prompt":
        from .build_block_selected import MODES

        modes, probe, args, focus = (
            MODES,
            "prefill_probe.cpp",
            ["q5-prompt"],
            ("full", "partial", "medium"),
        )
    elif suite == "dense":
        modes, probe, args, focus = (
            DENSE,
            "prefill_probe.cpp",
            ["tiles-quick"],
            ("q5_large", "q5_mid", "q8_large", "q8_wide"),
        )
    elif suite == "gate-tiles":
        from .build_gate_tiles import MODES

        modes, probe, args, focus = (
            MODES,
            "fusion_probe.cpp",
            ["gate-tiles"],
            ("project", "end", "middle"),
        )
    elif suite == "streams":
        modes, probe, args, focus = (
            STREAMS,
            "fusion_probe.cpp",
            ["quick"],
            ("streams", "shared"),
        )
    elif suite == "joint-prompt":
        from .build_joint_prompt import MODES

        modes, probe, args, focus = (
            MODES,
            "joint_prompt_probe.cpp",
            [],
            ("uniform", "skew", "boundary"),
        )
    elif suite == "experts":
        modes, probe, args, focus = (
            EXPERTS,
            "pair_probe.cpp",
            ["quick"],
            ("skew", "uniform"),
        )
    else:
        modes, probe, args, focus = (
            DELTA,
            "prefill_probe.cpp",
            ["delta_schedule"],
            ("long", "short", "delta"),
        )
    if modes_override is not None:
        modes = modes_override
    samples = {mode: [] for mode in modes}
    reference = {}
    failures = {}
    hashes = {}
    with tempfile.TemporaryDirectory() as directory:
        for r in range(rounds):
            for mode in modes if r % 2 == 0 else modes[::-1]:
                if mode in failures:
                    continue
                lib = root / mode
                binary = Path(directory) / mode
                try:
                    if r == 0:
                        hashes[mode] = hashlib.sha256(
                            (lib / LIBRARY).read_bytes()
                        ).hexdigest()
                        proc = run_probe(
                            root, lib, Path(__file__).with_name(probe), binary, args
                        )
                    else:
                        proc = subprocess.run(
                            [binary, *args], capture_output=True, check=True
                        )
                    if suite == "joint-prompt":
                        check_joint_prompt(mode, proc.stderr.decode(errors="replace"))
                    if suite in BLOCK_SUITES:
                        log = proc.stderr.decode(errors="replace")
                        if suite == "joint-experts":
                            check_joint(mode, log)
                        else:
                            check_block(
                                mode,
                                log,
                                uses_down=suite in ("verify-experts", "verify-down"),
                            )
                        if (
                            suite in ORDERED_BLOCKS
                            and "loaded kernel_moe_reduce_f32_n_expert_used=8"
                            not in log
                        ):
                            raise ValueError("Missing weighted expert reduction")
                    if (
                        suite == "gate-tiles"
                        and b"loaded kernel_mp_gated_projection" not in proc.stderr
                    ):
                        raise ValueError("Fused gate projection did not run")
                    if suite == "mixed-projection":
                        trace = Counter(
                            line
                            for line in proc.stderr.decode(
                                errors="replace"
                            ).splitlines()
                            if line.startswith("MP_MIXED ")
                        )
                        expected = Counter()
                        if mode not in ("control", "plan"):
                            for shape in (
                                "1536 1536 4 256 5 6",
                                "1536 256 4 256 6 5",
                                "1536 8960 4 8960 5 5",
                                "1280 512 8 2560 6 5",
                                "2048 1032 8 520 6 6",
                            ):
                                expected["MP_MIXED " + shape] = 81
                        if trace != expected:
                            raise ValueError(
                                f"Unexpected mixed projection trace {trace}"
                            )
                    if suite == "shared8-batch":
                        trace = Counter(
                            line
                            for line in proc.stderr.decode(
                                errors="replace"
                            ).splitlines()
                            if line.startswith("MP_TWIN ")
                        )
                        expected = Counter()
                        if mode not in ("control", "plan"):
                            expected.update(
                                {
                                    "MP_TWIN 2048 512 4": 32,
                                    "MP_TWIN 1024 3584 4": 12,
                                    "MP_TWIN 960 320 4": 64,
                                    "MP_TWIN 1536 768 8": 32,
                                    "MP_TWIN 4096 512 4": 16,
                                }
                            )
                        if trace != expected:
                            raise ValueError(f"Missing batched pairs {trace}")
                    if suite == "shared8":
                        from .build_shared_projection import check_dispatch

                        check_dispatch(
                            "twin2" if mode == "combined-projections" else mode,
                            proc.stderr.decode(errors="replace"),
                        )
                    if suite in ("q5-edges", "q5-transfer"):
                        check_q5_tiles(
                            "densefinal" if mode == "combined-projections" else mode,
                            proc.stderr.decode(errors="replace"),
                            transfer=suite == "q5-transfer",
                        )
                    if suite in ("stream8", "slender", "panels", "reuse8", "stage"):
                        check_projection_dispatch(
                            suite, mode, proc.stderr.decode(errors="replace")
                        )
                    if mode.startswith("split") and suite in ("verify-q5", "q5-repeat"):
                        if b"MP_DEMAND " not in proc.stderr:
                            raise ValueError("Missing packed Q5 dispatch")
                    if suite in ("verify-q5", "q5-repeat") and (
                        b"loaded kernel_mul_mv_q5_K_f32_reuse_" in proc.stderr
                    ) != (mode != "control"):
                        raise ValueError("Unexpected Q5 verification pipeline")
                    if suite in ("verify-q8", "verify-stripes"):
                        active = (
                            b"loaded kernel_mul_mv_q8_0_f32_columns_sync_"
                            in proc.stderr
                        )
                        if active != (suite == "verify-stripes" or mode != "control"):
                            raise ValueError("Unexpected Q8 verification pipeline")
                    if suite == "verify-halves" and (b"loaded kernel_mul_mv_q6_K_f32_tokens_halves_" in proc.stderr) != (mode != "control"):
                        raise ValueError("Unexpected Q6 single-block dispatch")
                    if suite in ("verify-locality", "verify-batch"):
                        log = proc.stderr.decode(errors="replace")
                        if "loaded kernel_mul_mv_q5_K_f32_team_" not in log or (
                            "loaded kernel_mul_mv_q6_K_f32_tokens_short_" in log
                        ) != (mode != "baseline"):
                            raise ValueError("Unexpected short projection dispatch")
                    if suite == "verify-stream":
                        check_teams("q5four", proc.stderr.decode(errors="replace"))
                    if suite == "verify-teams":
                        check_teams(mode, proc.stderr.decode(errors="replace"))
                    if suite == "short-swiglu":
                        check_glu(mode, proc.stderr.decode(errors="replace"))
                    if suite == "replay-conv":
                        check_replay_dispatches(
                            mode, proc.stderr.decode(errors="replace")
                        )
                    measures = results(suite, binary, proc)
                    outputs = {
                        k: [v["output_floats"], v["tensor_sha256"]]
                        for k, v in measures.items()
                    }
                    if not reference:
                        reference = outputs
                    if outputs != reference:
                        diff = [k for k in outputs if reference.get(k) != outputs[k]]
                        raise ValueError("Changed FP32 outputs " + str(diff))
                except (RuntimeError, ValueError, subprocess.CalledProcessError) as exc:
                    if mode == modes[0]:
                        raise
                    print(mode, str(exc)[-600:], flush=True)
                    failures[mode] = (
                        str(exc)
                        if isinstance(exc, ValueError)
                        else "build or execution failed"
                    )
                    continue
                samples[mode].append(
                    {k: v["median_ms"] for k, v in measures.items() if "median_ms" in v}
                )
                print(r, mode, [samples[mode][-1][k] for k in focus], flush=True)
    times = {
        m: {k: median(s[k] for s in rows) for k in rows[0]}
        for m, rows in samples.items()
        if len(rows) == rounds
    }
    return dict(
        suite=suite,
        rounds=rounds,
        metal_sha256=hashes,
        outputs=reference,
        failures=failures,
        median_ms=times,
        samples_ms=samples,
    )


if __name__ == "__main__":
    from .build_bulk import SIZES
    from .build_long_blocks import MODES as LONG_BLOCKS

    experiments = {"bulk": ("staged", *SIZES), "reorder": ("staged", "reorder", "cast")}
    from .build_dense_reuse import MODES as DENSE_REUSE
    from .build_dense_pitch import MODES as DENSE_PITCH

    experiments["dense-pitch"] = DENSE_PITCH
    from .build_block_selected import MODES as BLOCK_SELECTED

    experiments["selected-block"] = experiments["selected-dense"] = BLOCK_SELECTED
    experiments["dense-reuse"] = DENSE_REUSE
    experiments["long-blocks"] = LONG_BLOCKS
    from .build_prompt_reuse import MODES as PROMPT_REUSE
    from .build_expert_banks import WIDE
    from .build_prompt_heads import MODES as PROMPT_HEADS

    from .build_gate_rows import MODES as GATE_ROWS
    from .build_attention_index import MODES as INDEX
    from .build_glu_attention import MODES as COMBINED

    experiments["joint-glu"] = experiments["joint-attention"] = COMBINED
    experiments["prompt-reuse"] = PROMPT_REUSE
    experiments["gate-rows"] = GATE_ROWS

    experiments["attention-index"] = INDEX
    experiments["prompt-heads"] = PROMPT_HEADS
    experiments["expert-widths"] = WIDE
    from .build_q5_lanes import MODES as LANES, EXPANDED
    from .build_q5_tiles import PITCHES

    from .build_projection_stage import SLABS, LOCAL, CODES
    from .build_projection_stream import DEPTHS
    from .build_projection_fan import MODES as FAN

    experiments.update(
        {
            "stage-slab": SLABS,
            "stage-local": LOCAL,
            "stage-codes": CODES,
            "stream-depth": DEPTHS,
            "q5-fan": FAN,
        }
    )
    experiments["q5-lanes"] = LANES
    experiments["q5-widths"] = EXPANDED
    experiments["q5-pitches"] = PITCHES
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "suite",
        choices=[
            "recurrent",
            "experts",
            "streams",
            "gate-tiles",
            "dense",
            "attention",
            "attention-sustained",
            "joint-causal",
            "replay",
            "short-blocks",
            "decode-rows",
            "shared-mv",
            "k-locality",
            "tile-copy",
            "verify-teams",
            "verify-stream",
            "verify-locality",
            "verify-batch",
            "verify-q8",
            "verify-depths",
            "verify-q5",
            "stage",
            "reuse8",
            "stream8",
            "slender",
            "shared8",
            "shared8-batch",
            "mixed-projection",
            "panels",
            "q5-repeat",
            "verify-columns",
            "routes",
            "replay-conv",
            "expert-reuse",
            "expert-block",
            "ordered-block",
            "verify-experts",
            "verify-down",
            "joint-experts",
            "joint-prompt",
            "q5-prompt",
            "q5-edges",
            "q5-transfer",
            "short-swiglu",
            *experiments,
        ],
    )
    p.add_argument("root", type=Path)
    p.add_argument("out", type=Path)
    p.add_argument("--rounds", type=int, default=4)
    args = p.parse_args()
    if args.out.exists():
        p.error("Use a fresh path")
    override = experiments.get(args.suite)
    data = screen(
        args.root.resolve(),
        {
            "stage-slab": "stage",
            "stage-local": "stage",
            "stage-codes": "stage",
            "stream-depth": "stream8",
            "q5-fan": "q5-edges",
            "q5-lanes": "verify-q5",
            "q5-widths": "verify-q5",
            "q5-pitches": "q5-edges",
            "selected-block": "ordered-block",
            "joint-glu": "short-swiglu",
            "joint-attention": "attention",
            "attention-index": "attention",
            "gate-rows": "short-swiglu",
            "prompt-heads": "attention",
            "prompt-reuse": "experts",
            "expert-widths": "expert-reuse",
        }.get(args.suite, "dense" if override else args.suite),
        args.rounds,
        modes_override=override,
    )
    with args.out.open("x") as f:
        json.dump(data, f, indent=1, allow_nan=False)
        f.write("\n")
