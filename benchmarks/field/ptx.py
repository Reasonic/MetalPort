"""Launch only NVIDIA-emitted PTX. CUDA bodies are not loaded by this test."""

import argparse
import json
import os
from collections import Counter
from pathlib import Path

import torch

import metalport
from benchmarks.compatibility.fetch import digest
from benchmarks.field import guards, held, numerical, oracles, reserve_checks
from benchmarks.field.corpus import LOCK, RESERVE
from benchmarks.field.verify import read
from metalport import cupy_ops as cp
from metalport.benchmark import runtime_info
from metalport.compiler import use_compiler
from metalport.runtime import Unsupported


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--cache", type=Path, default=Path(".cache/ptx"))
    parser.add_argument("--count", type=int, default=2)
    parser.add_argument("--seed", type=int, default=850100)
    a = parser.parse_args()
    if not __debug__:
        parser.error("PTX checks require Python assertions")
    assert (
        torch.backends.mps.is_available()
        and a.count >= 2
        and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
    )
    torch.set_num_threads(1)
    info = runtime_info(torch)
    results = []
    with torch.inference_mode(), use_compiler(), metalport.enable("mps") as state:
        for panel, manifest, prior, groups in [
            (
                "primary",
                LOCK,
                "nvrtc",
                (
                    numerical.probes,
                    numerical.layouts,
                    numerical.voxels,
                    oracles.operators,
                ),
            ),
            ("reserve", RESERVE, "nvrtc-reserve", (held.probes, reserve_checks.probes)),
        ]:
            index = json.loads((a.cache / (panel + ".json")).read_bytes())
            assert index["manifest"] == manifest and index["nvrtc"] == "12.6.77"
            ops = {}
            rows = []
            for i, (item, ref) in enumerate(
                zip(index["rows"], read(prior)["rows"], strict=True)
            ):
                assert all(
                    item[k] == ref[k]
                    for k in ("entry", "program", "source", "compiled", "id", "arch")
                )
                path = a.cache / panel / f"{i}.ptx"
                assert digest(path.read_bytes()) == item["ptx"] == ref["ptx"]
                row = dict(
                    id=i, panel=panel, ptx=item["ptx"], passed=0, failed=0, guards={}
                )
                rows.append(row)
                try:
                    mod = cp.RawModule(path=str(path))
                    mod.compile()
                    (symbol,) = mod._kernels
                    ops[i] = mod.get_function(symbol)
                except Unsupported as exc:
                    row["rejected"] = str(exc).splitlines()[0][:128]
            assert len(rows) == 200
            print(panel, len(ops), "built", flush=True)
            for j in range(a.count):
                torch.manual_seed(a.seed + j)
                for group in groups:
                    for i, *args in group(j % 2):
                        if i not in ops:
                            continue
                        op = ops[i]
                        row = rows[i]
                        before = state.counts["compiler/llvm_metal"]
                        try:
                            err = numerical.check_launch(op.compiled, op, *args)
                            assert state.counts["compiler/llvm_metal"] == before + 1
                            if j < 2:
                                inputs, outputs, grid, block, *extra = args
                                for slot, member, cut in guards.cuts(inputs, outputs):
                                    reason = guards.probe(
                                        i,
                                        inputs,
                                        grid,
                                        block,
                                        extra[0] if extra else 0,
                                        panel == "reserve",
                                        True,
                                        slot,
                                        member,
                                        cut,
                                        8,
                                        prepared=op,
                                    )
                                    row["guards"][reason] = (
                                        row["guards"].get(reason, 0) + 1
                                    )
                            row["passed"] += 1
                            row["max_abs"] = max(row.get("max_abs", 0), err)
                        except Exception as exc:
                            if not row["failed"]:
                                print(
                                    panel,
                                    i,
                                    type(exc).__name__,
                                    str(exc)[:95],
                                    flush=True,
                                )
                                row["failure"] = str(exc)[:200]
                            row["failed"] += 1
                if j % 100 == 99:
                    print(panel, j + 1, flush=True)
            for i in ops:
                copies = (
                    2
                    if (panel, i) == ("primary", 150)
                    else 3
                    if (panel, i) == ("reserve", 58)
                    else 1
                )
                assert rows[i]["guards"] or rows[i]["failed"]
                assert rows[i]["passed"] + rows[i]["failed"] == copies * a.count
            results.extend(rows)
    assert info == runtime_info(torch)
    clean = sum(bool(r["passed"]) and not r["failed"] for r in results)
    bad = sum(r["failed"] for r in results)
    print(
        clean,
        "kernels passed",
        sum(r["passed"] for r in results),
        "launches passed",
        bad,
        "failures",
    )
    print(Counter(r["rejected"] for r in results if "rejected" in r).most_common(6))
    a.dest.parent.mkdir(exist_ok=True, parents=True)
    a.dest.write_text(
        json.dumps(
            dict(
                software=info,
                implicit_fallback=False,
                seed=a.seed,
                count=a.count,
                manifests=[LOCK, RESERVE],
                passed=clean,
                rows=results,
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    if bad or clean < 240:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
