"""Compile the isolated sparse attention test and compare all FP32 output bytes."""

import argparse
import hashlib
import json
import math
from pathlib import Path
import subprocess
import tempfile

from .build_moe import LIBRARY
from .prefill_trials import packed_dispatches


def verify_dispatches(log):
    # Eight executions per eligible graph. The 65,536-key graph and all
    # remaining fallback cases must stay on the plain index path.
    expected = {
        (1024, 16384, 2051),
        (513, 8192, 2051),
        (257, 2048, 1025),
        (2048, 12288, 2048),
        (512, 32768, 2048),
        (256, 65535, 1024),
        (257, 16384, 4096),
    }
    counts = packed_dispatches(log)
    actual = {(r["queries"], r["keys"], r["capacity"]) for r in counts}
    if actual != expected or any(r["dispatches"] != 8 for r in counts):
        raise ValueError(f"Unexpected packed attention dispatches {counts}")
    return counts


def run_probe(root, lib, probe, binary, arguments=()):
    subprocess.run(
        [
            "clang++",
            "-std=c++17",
            "-O2",
            "-I",
            root / "source/ggml/include",
            probe,
            "-L",
            lib,
            "-lggml-base",
            "-lggml-metal",
            "-Xlinker",
            "-rpath",
            "-Xlinker",
            lib,
            "-o",
            binary,
        ],
        check=True,
    )
    run = subprocess.run([binary, *arguments], capture_output=True)
    if run.returncode:
        raise RuntimeError(run.stderr.decode(errors="replace")[-2000:])
    return run


def parse_attention(run, count):
    rows, hashes = {}, {}
    offset = 0
    for line in run.stderr.decode().splitlines():
        if not line.startswith("probe "):
            continue
        config, ms = line[6:].split(" median_ms ")
        nq, _, heads, _, _, _, streams = map(int, config.split()[:7])
        size = nq * heads * streams * 256 * 4
        if (
            config in rows
            or not math.isfinite(float(ms))
            or float(ms) <= 0
            or size <= 0
        ):
            raise ValueError("Invalid attention measurement")
        rows[config] = float(ms)
        data = memoryview(run.stdout)[offset : offset + size]
        hashes[config] = hashlib.sha256(data).hexdigest()
        offset += size
    if len(rows) != count or len(run.stdout) != offset:
        raise ValueError("Incomplete tensor output")
    return rows, hashes


def check(root, baseline="stock", candidate="grouped", extended=False, packed=False):
    root = root.resolve()
    probe = Path(__file__).with_name("sparse_probe.cpp")
    result = {}
    with tempfile.TemporaryDirectory() as tmp:
        for name in (baseline, candidate):
            binary = Path(tmp) / name
            lib = root / name
            args = ("packed",) if packed else ("extended",) if extended else ()
            run = run_probe(root, lib, probe, binary, args)
            rows, hashes = parse_attention(
                run, 24 if packed else 16 if extended else 10
            )
            if name == baseline:
                reference = run.stdout
            elif (
                reference != run.stdout
                or rows.keys() != result[baseline]["median_ms"].keys()
            ):
                raise ValueError("Attention outputs or workload differ")
            result[name] = dict(
                backend_sha256=hashlib.sha256((lib / LIBRARY).read_bytes()).hexdigest(),
                tensor_sha256=hashlib.sha256(run.stdout).hexdigest(),
                output_floats=len(run.stdout) // 4,
                median_ms=rows,
            )
            if packed:
                result[name]["attention_sha256"] = hashes
        if packed:
            run = run_probe(
                root, root / "diagnostic", probe, Path(tmp) / "diagnostic", ("packed",)
            )
            if run.stdout != reference:
                raise ValueError("Diagnostic output differs from sparse reference")
            result[candidate]["diagnostic_dispatches"] = verify_dispatches(
                run.stderr.decode()
            )
    if result[baseline]["backend_sha256"] == result[candidate]["backend_sha256"]:
        raise ValueError("Expected distinct libraries")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    results = check(args.directory)
    with args.out.open("x") as f:
        json.dump(results, f, indent=2, allow_nan=False)
        f.write("\n")
    print("Matched", results["stock"]["output_floats"], "FP32 outputs across 10 shapes")
