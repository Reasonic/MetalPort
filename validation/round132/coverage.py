"""Run identical compiler and cache contracts against two installed versions."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import sys
import unittest
from importlib.util import find_spec

import torch
from metalport.benchmark import runtime_info

TESTS = Path(__file__).resolve().parents[2] / "tests"
CASES = {
    "U01": "test_portable_math.DeviceMath.test_cuda",
    "U02": "test_portable_math.DeviceMath.test_triton",
    "U03": "test_portable_math.DeviceMath.test_extension",
    "U04": "test_portable_math.DeviceMath.test_cupy",
    "U07": "test_kv_reserve.CacheTests.test_chunk_growth_and_strides",
}


def measure():
    sys.path.insert(0, str(TESTS))
    results = {}
    for key, name in CASES.items():
        suite = unittest.defaultTestLoader.loadTestsFromName(name)
        result = unittest.TestResult()
        suite.run(result)
        assert result.testsRun == 1 and not result.skipped
        errors = result.errors + result.failures
        for _, text in errors:
            if not any(
                word in text
                for word in (
                    "metalport.runtime.Unsupported:",
                    "AssertionError:",
                    "ModuleNotFoundError: No module named 'triton'",
                )
            ):
                raise RuntimeError(text)
        results[key] = dict(
            test=name,
            passed=result.wasSuccessful(),
            failures=[
                next(
                    line
                    for line in error.splitlines()
                    if line.startswith(
                        (
                            "metalport.runtime.Unsupported:",
                            "AssertionError:",
                            "ModuleNotFoundError:",
                        )
                    )
                )
                for _, error in errors
            ],
        )
    return dict(
        software=runtime_info(torch),
        cases=results,
        tests_sha256={
            p: hashlib.sha256((TESTS / p).read_bytes()).hexdigest()
            for p in ("test_portable_math.py", "test_kv_reserve.py")
        },
        hardware=dict(
            mps_count=torch.mps.device_count(),
            chip=torch.backends.mps.get_name(),
            cuda_count=torch.cuda.device_count(),
            cuda_build=torch.version.cuda,
            nccl=torch.distributed.is_nccl_available(),
            mps_graph=hasattr(torch.mps, "Graph"),
            tensorrt_package=find_spec("tensorrt") is not None,
        ),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if (
        not __debug__
        or os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") != "0"
        or args.output.exists()
    ):
        parser.error(
            "Use a fresh file, enable assertions and disable implicit fallback"
        )
    summary = measure()
    print({k: v["passed"] for k, v in summary["cases"].items()})
    with args.output.open("x") as f:
        json.dump(summary, f, indent=2)
        f.write("\n")
