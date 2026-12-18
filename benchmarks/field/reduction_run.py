"""Numerically compare pinned compiled Triton reductions with the CPU interpreter."""

import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path

import torch

import metalport
from benchmarks.compatibility.fetch import digest
from benchmarks.cupy.run import reason
from benchmarks.field.reduction_oracle import reference
from benchmarks.field.reductions import CACHE, LOCKS, export_name, references
from metalport.benchmark import runtime_info
from metalport.compiler import use_compiler
from metalport.compiler.session import TritonKernel


def verify(row, op, seed, block, rblock=128):
    inputs, ref = reference(row, seed, rblock)
    buffers = []
    offset = 1 + seed % 17
    for x in inputs:
        buf = torch.full((x.numel() + offset + 3,), -517.0, device="mps", dtype=x.dtype)
        buf[offset:-3].copy_(x)
        buffers.append(buf)
    op[((row["x"] + block - 1) // block,)](
        *(v[offset:-3] for v in buffers),
        row["x"],
        row["width"],
        **op_constants(row, block, rblock),
    )
    err = 0.0
    for before, want, buf in zip(inputs, ref, buffers, strict=True):
        got = buf.cpu()
        assert (got[:offset] == -517).all() and (got[-3:] == -517).all()
        y = got[offset:-3]
        if before is want:
            assert torch.equal(y, want)
        else:
            assert torch.isfinite(want).all() and torch.isfinite(y).all()
            torch.testing.assert_close(y, want, atol=3e-5, rtol=3e-5)
            err = max(err, float((y - want).abs().max()))
    return err


def op_constants(row, block, rblock):
    opts = {"XBLOCK": block}
    if row["name"].startswith("triton_red_"):
        opts["RBLOCK"] = rblock
    return opts


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, default=511000)
    p.add_argument("--block", type=int, default=1)
    p.add_argument("--warps", type=int, default=1)
    p.add_argument("--count", type=int, default=1)
    p.add_argument("--suite", choices=tuple(LOCKS), default="reductions")
    p.add_argument("--rblock", type=int, default=128)
    a = p.parse_args()
    assert (
        __debug__
        and torch.backends.mps.is_available()
        and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
        and a.count >= 1
    )
    torch.set_num_threads(1)
    info = runtime_info(torch)
    base = json.loads((CACHE / (a.suite + ".json")).read_text())
    exports = json.loads(export_name(a.suite, a.block, a.warps, a.rblock).read_text())
    records = []
    start = time.monotonic()
    with torch.inference_mode(), use_compiler(), metalport.enable("mps") as state:
        for i, (row, exp, pin) in enumerate(
            zip(base, exports, references(a.suite), strict=True)
        ):
            assert (
                exp["digest"] == pin["digest"] == row["digest"]
                and exp["name"] == pin["name"]
            )
            assert exp["warps"] == a.warps and exp["constants"] == op_constants(
                row, a.block, a.rblock
            )
            assert {k: v for k, v in row.items() if k != "src"} == pin
            item = dict(
                id=i,
                name=pin["name"],
                digest=pin["digest"],
                llvm=digest(exp["llvm"]),
                passed=0,
                max_abs=0.0,
            )
            try:
                op = TritonKernel(exp)
                for j in range(a.count):
                    old = state.counts["compiler/llvm_metal"]
                    error = verify(
                        row, op, a.seed + i + len(base) * j, a.block, a.rblock
                    )
                    assert old + 1 == state.counts["compiler/llvm_metal"]
                    item["max_abs"] = max(item["max_abs"], error)
                    item["passed"] += 1
            except Exception as exc:
                item["failure"] = reason(exc) or type(exc).__name__
                if a.count == 1:
                    print(i, item["failure"][:95], flush=True)
            records.append(item)
            if (i + 1) % 25 == 0:
                print(
                    i + 1,
                    round(time.monotonic() - start, 1),
                    sum(x["passed"] for x in records),
                    flush=True,
                )
    assert info == runtime_info(torch)
    data = dict(
        software=info,
        manifest=LOCKS[a.suite],
        rblock=a.rblock if a.suite == "loops" else None,
        implicit_fallback=False,
        seed=a.seed,
        block=a.block,
        warps=a.warps,
        count=a.count,
        rows=records,
        seconds=time.monotonic() - start,
    )
    a.output.write_text(json.dumps(data, indent=2) + "\n")
    failures = Counter(x["failure"] for x in records if "failure" in x)
    print(len(records) - failures.total(), failures.most_common(6))
    if failures:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
