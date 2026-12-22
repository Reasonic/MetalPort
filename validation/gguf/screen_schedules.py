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


def screen(root, suite, rounds, *, modes_override=None):
    if rounds < 2 or rounds % 2:
        raise ValueError("Use an even number of rounds")
    if suite == "replay":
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

    experiments = {"bulk": ("staged", *SIZES), "reorder": ("staged", "reorder", "cast")}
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
        "dense" if override else args.suite,
        args.rounds,
        modes_override=override,
    )
    with args.out.open("x") as f:
        json.dump(data, f, indent=1, allow_nan=False)
        f.write("\n")
