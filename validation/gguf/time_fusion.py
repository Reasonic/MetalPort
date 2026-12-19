"""Repeat fusion or matrix probes with normal command scheduling and alternate build order."""

import argparse
import hashlib
import json
from pathlib import Path
import statistics
import subprocess
import tempfile

from .build_moe import LIBRARY
from .check_prefill import (
    FUSION_CASES,
    MATRIX_CASES,
    PAIR_CASES,
    PAIR_SIDE,
    PRODUCT_CASES,
    PRODUCT_SIDE,
    SIDE_OUTPUTS,
    TILE_CASES,
    parse_results,
)
from .check_sparse import parse_attention, run_probe

ATTENTION_CASES = {
    "1024 16384 16 2 2051 1 1 interleaved 0 cap 0.0",
    "2048 12288 16 2 2048 1 1 interleaved 1 cap 0.0",
    "257 2048 32 2 1025 1 2 interleaved 0 cap 0.0",
    "512 32768 16 2 2048 1 1 interleaved 1 cap 0.0",
}


BLOCK_CASES = {
    "1025 8192 16 2 2051 1 1 interleaved 1 cap 0.0",
    "512 32768 16 2 2048 1 1 interleaved 0 cap 0.0",
    "2048 16384 16 2 2048 1 1 interleaved 1 cap 0.0",
}


def measure(
    root,
    verified,
    rounds=4,
    quick=False,
    matrix=False,
    pair=False,
    tiles=False,
    packed=False,
    staged=False,
    product=False,
    locality=None,
    joint=None,
):
    if joint:
        locality = joint
    if locality not in (None, "dense", "attention", "blocks"):
        raise ValueError("Unknown locality protocol")
    tiles = tiles or locality == "dense"
    packed = packed or locality in ("attention", "blocks")
    protocol = "quick" if quick else "timing"
    if rounds < 2 or rounds % 2:
        raise ValueError("Use an even number of rounds for balanced order")
    root = root.resolve()
    if staged or product:
        modes = ("packed", "staged")
        if product:
            cases, side, prefix = PRODUCT_CASES, PRODUCT_SIDE, "product_"
            probe = "product_probe.cpp"
        else:
            cases, side, prefix = PAIR_CASES, PAIR_SIDE, "pair_"
            probe = "pair_probe.cpp"
    elif packed:
        if quick:
            raise ValueError("Packed attention uses four warmups and 15 measurements")
        modes = ("tiles", "packed")
        cases = ATTENTION_CASES
        if locality == "blocks":
            protocol, cases = "blocks", BLOCK_CASES
        probe = "sparse_probe.cpp"
    elif tiles:
        modes = ("pair", "tiles")
        cases, side, prefix = TILE_CASES, set(), "tiles_"
        probe = "prefill_probe.cpp"
        protocol = "tiles-quick" if quick else "tiles"
    elif pair:
        modes = ("matrix", "pair")
        cases, side, prefix = PAIR_CASES, PAIR_SIDE, "pair_"
        probe = "pair_probe.cpp"
    elif matrix:
        modes = ("fusion", "matrix")
        cases, side, prefix = MATRIX_CASES, set(), "matrix_"
        probe = "prefill_probe.cpp"
        protocol = "matrix-quick" if quick else "matrix"
    else:
        modes = ("projection", "fusion")
        cases, side, prefix = FUSION_CASES, SIDE_OUTPUTS, "fusion_"
        probe = "fusion_probe.cpp"
    if locality:
        modes = ("staged", "joint" if joint else "locality")
    results = {}
    for mode in modes:
        sha = hashlib.sha256((root / mode / LIBRARY).read_bytes()).hexdigest()
        if sha != verified[mode]["backend_sha256"]:
            raise ValueError(f"Run check_prefill --{modes[1]} on these builds first")
        results[mode] = {"backend_sha256": sha, "samples_ms": []}
    if results[modes[0]]["backend_sha256"] == results[modes[1]]["backend_sha256"]:
        raise ValueError("Identical backends")
    with tempfile.TemporaryDirectory() as tmp:
        for i in range(rounds):
            for mode in modes[::-1] if i % 2 else modes:
                binary = Path(tmp) / mode
                if i == 0:
                    run = run_probe(
                        root,
                        root / mode,
                        Path(__file__).with_name(probe),
                        binary,
                        (protocol,),
                    )
                else:
                    run = subprocess.run(
                        [binary, protocol], check=True, capture_output=True
                    )
                if b"ggml_metal_free: -" in run.stderr:
                    raise ValueError("Fusion debugging still enabled")
                if packed:
                    timings, hashes = parse_attention(run, len(cases))
                    if locality == "blocks":
                        # Separate masks from the packed suite. Anchor all
                        # rounds to the first run of the staged control.
                        if i == 0 and mode == modes[0]:
                            reference = hashes
                        results[mode]["blocks_sha256"] = hashes
                        match = hashes == reference
                    else:
                        match = all(
                            hashes.get(name) == verified[ref]["attention_sha256"][name]
                            for name in cases
                            for ref in modes
                        )
                    if set(timings) != cases or not match:
                        raise ValueError("Sparse attention workload or output changed")
                    results[mode]["samples_ms"].append(timings)
                    continue
                rows = parse_results(run.stdout.decode(), cases | side, side)
                for name, row in rows.items():
                    for ref in modes:
                        control = verified[ref]["operations"][prefix + name]
                        if any(
                            row[key] != control[key]
                            for key in ("output_floats", "tensor_sha256")
                        ):
                            raise ValueError(f"Output changed for {mode} {name}")
                results[mode]["samples_ms"].append(
                    {k: rows[k]["median_ms"] for k in sorted(cases)}
                )
    for record in results.values():
        record["median_ms"] = {
            k: statistics.median(r[k] for r in record["samples_ms"])
            for k in sorted(cases)
        }
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("verified", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--rounds", type=int, default=4)
    parser.add_argument(
        "--quick",
        action="store_true",
        help="Two warmups and 11 measurements per round instead of 16 and 65",
    )
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument(
        "--pair", action="store_true", help="Compare matrix and paired expert kernels"
    )
    mode.add_argument(
        "--matrix", action="store_true", help="Compare fusion and matrix kernels"
    )
    mode.add_argument(
        "--tiles", action="store_true", help="Compare pair and dense tile scheduling"
    )
    mode.add_argument(
        "--packed", action="store_true", help="Time four sparse attention shapes"
    )
    mode.add_argument(
        "--staged", action="store_true", help="Compare packed and staged experts"
    )
    mode.add_argument(
        "--product", action="store_true", help="Time fused sigmoid products"
    )
    mode.add_argument(
        "--locality",
        choices=("dense", "attention", "blocks"),
        help="Compare staged and locality kernels",
    )
    mode.add_argument(
        "--joint",
        choices=("dense", "attention", "blocks"),
        help="Compare joint and staged kernels",
    )
    args = parser.parse_args()
    results = measure(
        args.directory,
        json.loads(args.verified.read_bytes()),
        args.rounds,
        args.quick,
        args.matrix,
        args.pair,
        args.tiles,
        args.packed,
        args.staged,
        args.product,
        args.locality,
        args.joint,
    )
    with args.out.open("x") as f:
        json.dump(results, f, indent=2, allow_nan=False)
        f.write("\n")
    for key in sorted(next(iter(results.values()))["median_ms"]):
        print(key, *(round(r["median_ms"][key], 4) for r in results.values()))
