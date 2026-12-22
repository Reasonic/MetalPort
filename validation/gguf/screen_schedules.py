"""Check tensor outputs and time Metal schedules in alternating order."""

import argparse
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

SHORT = {"delta", "below", "strided", "odd", "small", "channel", "decode"}
LONG = {"long", "short", "boundary", "odd_strided"}


def results(suite, binary, first):
    if suite == "expert-reuse":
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
    if suite == "attention":
        from .check_sparse import parse_attention

        times, hashes = parse_attention(first, 24)
        rows = {}
        for config, ms in times.items():
            nq, _, heads, _, _, _, streams = map(int, config.split()[:7])
            rows[config] = dict(
                tensor_sha256=hashes[config],
                output_floats=nq * heads * streams * 256,
                median_ms=ms,
            )
        return rows
    if suite == "dense":
        from .check_prefill import TILE_CASES

        return parse_results(first.stdout.decode(), TILE_CASES)
    if suite == "streams":
        from .check_prefill import FUSION_CASES, SIDE_OUTPUTS

        return parse_results(
            first.stdout.decode(), FUSION_CASES | SIDE_OUTPUTS, SIDE_OUTPUTS
        )
    if suite == "experts":
        return parse_results(first.stdout.decode(), PAIR_CASES | PAIR_SIDE, PAIR_SIDE)
    extra = subprocess.run([binary, "delta"], capture_output=True, check=True)
    return {
        **parse_results(first.stdout.decode(), LONG),
        **parse_results(extra.stdout.decode(), SHORT),
    }


def check_replay_dispatches(mode, stderr):
    from collections import Counter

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
    if suite == "expert-reuse":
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
    elif suite == "attention":
        modes, probe, args, focus = ATTENTION, "sparse_probe.cpp", ["packed"], ()
    elif suite == "dense":
        modes, probe, args, focus = (
            DENSE,
            "prefill_probe.cpp",
            ["tiles-quick"],
            ("q5_large", "q5_mid", "q8_large", "q8_wide"),
        )
    elif suite == "streams":
        modes, probe, args, focus = (
            STREAMS,
            "fusion_probe.cpp",
            ["quick"],
            ("streams", "shared"),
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
    experiments["long-blocks"] = LONG_BLOCKS
    from .build_prompt_reuse import MODES as PROMPT_REUSE
    from .build_expert_banks import WIDE

    experiments["prompt-reuse"] = PROMPT_REUSE
    experiments["expert-widths"] = WIDE
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "suite",
        choices=[
            "recurrent",
            "experts",
            "streams",
            "dense",
            "attention",
            "replay",
            "short-blocks",
            "decode-rows",
            "shared-mv",
            "k-locality",
            "tile-copy",
            "verify-columns",
            "routes",
            "replay-conv",
            "expert-reuse",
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
        {"prompt-reuse": "experts", "expert-widths": "expert-reuse"}.get(
            args.suite, "dense" if override else args.suite
        ),
        args.rounds,
        modes_override=override,
    )
    with args.out.open("x") as f:
        json.dump(data, f, indent=1, allow_nan=False)
        f.write("\n")
