"""Compare full tensor digests between the two b13044 prefill builds."""

import argparse
import json
from collections import Counter
from pathlib import Path
import re
import tempfile
import math

from .check_sparse import check, run_probe

CASES = {
    "delta",
    "below",
    "strided",
    "odd",
    "small",
    "channel",
    "decode",
    "gate_up",
    "down",
    "tail",
    "q5_K",
    "q8_0",
    "q8_narrow",
    "q6_K",
    "q8_tail",
}


ROUTE_CASES = {
    "wide",
    "narrow",
    "q4",
    "balanced",
    "single",
    "hot",
    "padded",
    "padded_q4",
    "skipped",
    "fallback",
}

PROJECTION_CASES = {
    "gate_2k",
    "out_2k",
    "narrow_2k",
    "q6_2k",
    "wide_2k",
    "small_2k",
    "q5_edge",
    "q5_single_block",
}


PAIR_FUSED = {"skew", "uniform", "q4", "padded", "q4_tail", "skipped", "one"}
PAIR_CASES = PAIR_FUSED | {
    "short",
    "small",
    "other_ids",
    "other_x",
    "mixed_types",
    "visible",
    "extra_use",
    "geglu",
}
PAIR_SIDE = {"visible_gate"}
PAIR_LABEL = "MUL_MAT_ID+MUL_MAT_ID+GLU"


def parse_pairs(stdout, stderr, candidate):
    counts = re.findall(r"ggml_metal_free: - (\S+): (\d+)", stderr)
    actual = sum(int(n) for label, n in counts if label == PAIR_LABEL)
    expected = len(PAIR_FUSED) * 13 if candidate else 0
    if actual != expected:
        raise ValueError(
            f"Unexpected expert pair dispatches {actual}, expected {expected}"
        )
    rows = parse_results(stdout, PAIR_CASES | PAIR_SIDE, PAIR_SIDE)
    return {"pair_" + name: row for name, row in rows.items()}, actual


TILE_CASES = {
    "q5_large",
    "q5_mid",
    "q5_tail",
    "q5_odd",
    "q5_small",
    "q8_large",
    "q8_wide",
    "q8_mid",
    "q8_narrow",
    "q8_tail",
    "q8_short",
    "q8_odd",
    "q8_small",
    "q8_batched",
}

MATRIX_CASES = {
    "q5_wide",
    "q5_odd",
    "q5_min",
    "q5_short",
    "q5_narrow",
    "q5_small_k",
    "q4_skew",
    "q4_uniform",
    "q4_ragged",
    "iq4_control",
}


# Measure the primary outputs and hash all observable side effects. Each
# eligible shape must dispatch 13 times (two warmups and eleven timed trials).
FUSION_CASES = {
    "conv",
    "partial",
    "short",
    "exposed",
    "separate",
    "project",
    "odd",
    "reshaped",
    "full_grid",
    "boundary",
    "tiny",
    "live",
    "streams",
    "shared",
    "resnet",
    "small",
    "tail",
    "visible",
    "decode",
}
SIDE_OUTPUTS = {
    "conv_cache",
    "partial_cache",
    "short_cache",
    "exposed_cache",
    "exposed_cat",
    "separate_cache",
    "separate_original",
    "live_mm",
    "streams_residual",
    "shared_residual",
    "resnet_residual",
    "small_residual",
    "tail_residual",
    "visible_residual",
    "visible_norm",
    "decode_residual",
}
DISPATCHES = {
    "CONCAT+CPY+SSM_CONV+UNARY": 26,
    "MUL_MAT+DSV4_HC_PRE": 39,
    "DSV4_HC_POST+RMS_NORM+MUL": 26,
    "ADD+RMS_NORM+MUL": 26,
}


def parse_fusions(stdout, stderr, candidate):
    counts = {}
    for op, count in re.findall(r"ggml_metal_free: - (\S+): (\d+)", stderr):
        if op in DISPATCHES:
            counts[op] = counts.get(op, 0) + int(count)
    if counts != (DISPATCHES if candidate else {}):
        raise ValueError(f"Unexpected fused dispatches {counts}")
    rows = parse_results(stdout, FUSION_CASES | SIDE_OUTPUTS, SIDE_OUTPUTS)
    return {"fusion_" + k: v for k, v in rows.items()}, counts


def parse_results(stdout, cases=CASES, side=()):
    results = {}
    for line in stdout.splitlines():
        name, count, *timing, digest = line.split()
        if len(timing) != (0 if name in side else 1):
            raise ValueError("Unexpected operation timing")
        if (
            name in results
            or int(count) <= 0
            or not re.fullmatch("[0-9a-f]{64}", digest)
        ):
            raise ValueError("Invalid operation measurement")
        results[name] = dict(output_floats=int(count), tensor_sha256=digest)
        if timing:
            ms = float(timing[0])
            if not math.isfinite(ms) or ms <= 0:
                raise ValueError("Invalid operation timing")
            results[name]["median_ms"] = ms
    if results.keys() != cases:
        raise ValueError("Incomplete operation probe")
    return results


def compare(reference, candidate):
    if reference.keys() != candidate.keys() or not CASES.issubset(reference):
        raise ValueError("Mismatched operation cases")
    for key in reference:
        for field in ("output_floats", "tensor_sha256"):
            if reference[key][field] != candidate[key][field]:
                raise ValueError(f"Different {field} for {key}")


PRODUCT_CASES = {
    "strided",
    "contiguous",
    "other_width",
    "unaligned",
    "visible",
    "square",
    "short",
    "tail",
}
PRODUCT_SIDE = {
    "strided_aux",
    "other_width_aux",
    "visible_aux",
    "visible_gate",
    "short_aux",
}


def check_staged(root, tmp, results, baseline, candidate):
    # Include the diagnostic library to prove that both new paths were exercised.
    for kind, cases, side, label, expected in [
        (
            "storage",
            {
                "exact",
                "insufficient",
                "ragged",
                "holes",
                "many_experts",
                "visible_large",
            },
            {"visible_large_gate"},
            "MPSTAGE",
            {
                "513 1024 256": 13,
                "257 768 259": 13,
                "256 512 384": 13,
                "511 1536 512": 13,
            },
        ),
        ("pair", PAIR_CASES, PAIR_SIDE, "MPSTAGE", {"2048 2048 512": 26}),
        (
            "product",
            PRODUCT_CASES,
            PRODUCT_SIDE,
            "MPPRODUCT",
            {"3 8388608": 13, "2 8388608": 13, "3 198144": 13},
        ),
    ]:
        probe = "pair" if kind == "storage" else kind
        source = Path(__file__).with_name(probe + "_probe.cpp")
        runs = ["diagnostic"] if kind == "pair" else [baseline, candidate, "diagnostic"]
        for name in runs:
            run = run_probe(
                root,
                root / name,
                source,
                tmp / (kind + "-" + name + "-check"),
                ("storage",) if kind == "storage" else (),
            )
            rows = parse_results(run.stdout.decode(), cases | side, side)
            counts = Counter(
                re.findall(rf"^{label} ([0-9 ]+)$", run.stderr.decode(), re.MULTILINE)
            )
            if name == "diagnostic":
                if counts != Counter(expected):
                    raise ValueError(f"Unexpected {label} counts {counts}")
                results[candidate].setdefault(label, {}).update(counts)
                for key, row in rows.items():
                    control = results[baseline]["operations"][kind + "_" + key]
                    if any(
                        control[k] != row[k] for k in ("output_floats", "tensor_sha256")
                    ):
                        raise ValueError(f"Diagnostic mismatch for {kind} {key}")
            else:
                results[name]["operations"].update(
                    {kind + "_" + k: r for k, r in rows.items()}
                )


def check_all(
    root,
    moe=False,
    projection=False,
    fusion=False,
    matrix=False,
    pair=False,
    tiles=False,
    packed=False,
    staged=False,
    locality=False,
    joint=False,
):
    staged = staged or locality or joint
    packed = packed or staged
    tiles = tiles or packed
    pair = pair or tiles
    matrix = matrix or pair
    fusion = fusion or matrix
    root = root.resolve()
    baseline, candidate = ("optimized", "moe") if moe else ("grouped", "optimized")
    cases = CASES | ROUTE_CASES if moe else CASES
    arguments = ("extended",) if moe else ()
    if projection or fusion:
        baseline, candidate = (
            ("projection", "fusion") if fusion else ("moe", "projection")
        )
        cases = CASES | ROUTE_CASES | PROJECTION_CASES
        arguments = ("projection",)
    if matrix:
        baseline, candidate = "fusion", "matrix"
    if pair:
        baseline, candidate = "matrix", "pair"
    if tiles:
        baseline, candidate = "pair", "tiles"
    if packed:
        baseline, candidate = "tiles", "packed"
    if staged:
        baseline, candidate = "packed", "staged"
    if locality:
        baseline, candidate = "staged", "locality"
    if joint:
        baseline, candidate = "staged", "joint"
    results = check(
        root, baseline, candidate, extended=projection or fusion, packed=packed
    )
    probe = Path(__file__).with_name("prefill_probe.cpp")
    with tempfile.TemporaryDirectory() as tmp:
        for name, record in results.items():
            run = run_probe(root, root / name, probe, Path(tmp) / name, arguments)
            record["operations"] = parse_results(run.stdout.decode(), cases)
            if fusion:
                run = run_probe(
                    root,
                    root / name,
                    probe.with_name("fusion_probe.cpp"),
                    Path(tmp) / ("fused-" + name),
                )
                rows, counts = parse_fusions(
                    run.stdout.decode(),
                    run.stderr.decode(),
                    matrix or name == candidate,
                )
                record["operations"].update(rows)
                record["fusion_dispatches"] = counts
            if matrix:
                run = run_probe(
                    root,
                    root / name,
                    probe,
                    Path(tmp) / ("matrix-" + name),
                    ("matrix-quick",),
                )
                rows = parse_results(run.stdout.decode(), MATRIX_CASES)
                record["operations"].update({"matrix_" + k: v for k, v in rows.items()})
            if pair:
                run = run_probe(
                    root,
                    root / name,
                    probe.with_name("pair_probe.cpp"),
                    Path(tmp) / ("pair-" + name),
                )
                rows, count = parse_pairs(
                    run.stdout.decode(), run.stderr.decode(), tiles or name == candidate
                )
                record["operations"].update(rows)
                record["fusion_dispatches"][PAIR_LABEL] = count
            if tiles:
                run = run_probe(
                    root,
                    root / name,
                    probe,
                    Path(tmp) / ("tiles-" + name),
                    ("tiles-quick",),
                )
                rows = parse_results(run.stdout.decode(), TILE_CASES)
                record["operations"].update({"tiles_" + k: v for k, v in rows.items()})
        if staged:
            check_staged(root, Path(tmp), results, baseline, candidate)
    compare(results[baseline]["operations"], results[candidate]["operations"])
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--moe",
        action="store_true",
        help="Compare optimized and moe with additional expert cases",
    )
    mode.add_argument(
        "--projection",
        action="store_true",
        help="Compare moe and projection on long prompts and boundary cases",
    )
    mode.add_argument(
        "--fusion",
        action="store_true",
        help="Compare projection and fusion, including retained outputs and cache state",
    )
    mode.add_argument(
        "--matrix",
        action="store_true",
        help="Compare fusion with the paired Q5_K and vector Q4_K kernels",
    )
    mode.add_argument(
        "--pair",
        action="store_true",
        help="Compare matrix and paired expert kernels, including guarded fallbacks",
    )
    mode.add_argument(
        "--tiles", action="store_true", help="Compare pair and dense tile scheduling"
    )
    mode.add_argument(
        "--packed",
        action="store_true",
        help="Check packed sparse attention and wide-cache fallback",
    )
    mode.add_argument(
        "--staged", action="store_true", help="Compare packed and staged experts"
    )
    mode.add_argument(
        "--locality", action="store_true", help="Compare staged and locality kernels"
    )
    mode.add_argument(
        "--joint", action="store_true", help="Check Q5 tiles and sparse indexing"
    )
    args = parser.parse_args()
    results = check_all(
        args.directory,
        args.moe,
        args.projection,
        args.fusion,
        args.matrix,
        args.pair,
        args.tiles,
        args.packed,
        args.staged,
        args.locality,
        args.joint,
    )
    with args.out.open("x") as f:
        json.dump(results, f, indent=2, allow_nan=False)
        f.write("\n")
    result = next(iter(results.values()))
    print(
        "Matched",
        len(result["median_ms"]),
        "attention cases and",
        len(result["operations"]),
        "other output tensors",
    )
