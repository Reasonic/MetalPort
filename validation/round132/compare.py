"""Paired native, v0.30 and optimized inference with pinned controls."""

import argparse
from contextlib import contextmanager
import importlib.util
import json
import os
from pathlib import Path
from unittest.mock import patch

import torch
from metalport import infer_paged
from metalport.compiler import decode, kv_reserve
from validation.round130.compare import SIZES, release_class, run
from fetch_ports import digest

SOURCES = {
    "compiler/kv_reserve.py": "6b09e0606e2f770f591793faed8bf423a8f47eae5212edc856e03de7b85536c0",
    "linear_cache.py": "2ef85bf2ca4546b08c19c7a01a1f86064a7c6af86795bd1d593a6e411874c497",
    "linear_cache.metal": "47209d42ef1dcf2b711566abf878752009ee9dbd420a91f6540171d753bc26a6",
    "infer_paged.py": "c783229443e8d13c1362208639334aa9fb2d721de3281d9855b2faa37fb21496",
    "infer_paged.metal": "2cc4cd8a0bce0e8eb4cfbd6317824c1268d8a47529ad3422306a04a7c6739b73",
    "query_tile.metal": "0fa8265308c91ad27683bf75f0f736e7f68b8f771e7f195628331b5ca23842dd",
}


def load(folder, file, name):
    if digest(folder / file, "sha256") != SOURCES[file]:
        raise ValueError(f"Unexpected v0.30 file {file}")
    spec = importlib.util.spec_from_file_location(name, folder / file)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def control(folder):
    release = release_class(folder, SOURCES)
    old = load(folder, "infer_paged.py", "metalport._v030_paged")
    reserve = load(folder, "compiler/kv_reserve.py", "metalport.compiler._v030_kv")

    @contextmanager
    def baseline():
        with (
            patch.object(decode, "attach", lambda *_: None),
            patch.object(infer_paged, "_library", old._library),
            patch.object(kv_reserve, "install", reserve.install),
        ):
            yield

    return release, baseline


def measure(model, folder):
    release, baseline = control(folder)
    prev = json.loads(
        (
            Path(__file__).resolve().parents[2]
            / "evidence"
            / "round131"
            / f"{model}.json"
        ).read_text()
    )
    result = run(
        model,
        release,
        baseline="v030",
        candidate="optimized",
        sources=SOURCES,
        control=baseline,
        baseline_report=prev,
    )
    if model != "gemma":
        for name in ("compiler/decode_rotary", "compiler/decode_norm"):
            assert result["counts"]["optimized_warm"][name] > 0 and not result[
                "counts"
            ]["v030_warm"].get(name)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("model", choices=SIZES)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    if (
        not __debug__
        or os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") != "0"
        or args.out.exists()
    ):
        parser.error(
            "Enable assertions, disable implicit MPS fallback and use fresh output names"
        )
    torch.set_num_threads(1)
    report = measure(args.model, args.baseline)
    with args.out.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
