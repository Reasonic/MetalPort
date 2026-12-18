"""Perturb input distributions, storage offsets and caller shapes without editing source."""

import argparse
import json
import os
import time
from collections import Counter
from pathlib import Path

import numpy as np
import torch

import metalport
from benchmarks.compatibility.run import check, oracle
from benchmarks.frontier.boundaries import binding
from benchmarks.frontier.fetch import CUDA, DATA, TRITON, kernels, triton
from benchmarks.frontier.host_checks import inputs
from benchmarks.frontier.numerical import recipes
from metalport.benchmark import runtime_info
from metalport.compiler import TritonKernel, use_compiler


def sample(seed, n):
    """Keep earlier loads stable if a later load extends the same input.

    Use an independent generator for sentinels so a longer random vector
    does not change the first n sentinel draws.
    """
    rng = np.random.default_rng(seed)
    values = rng.uniform(-0.97, 1.13, n).astype("f")
    special = np.array([-1, -0.5, -0.0, 0.0, 0.25, 0.5, 1, 2, 3, 4], dtype="f")
    values[::2] = np.random.default_rng(seed + 2**32).choice(
        special, size=values[::2].shape
    )
    return values


def resident(t, offset):
    v = torch.full(
        (t.numel() + offset + 4,),
        (-516.25 if t.is_floating_point() else True if t.dtype == torch.bool else -516),
        device="mps",
        dtype=t.dtype,
    )
    out = v.narrow(0, offset, t.numel()).view_as(t)
    out.copy_(t)
    return v, out


def verify(v, start, y):
    ref = v.cpu()
    guard = (
        -516.25
        if ref.is_floating_point()
        else True
        if ref.dtype == torch.bool
        else -516
    )
    assert ref[:start].eq(guard).all() and ref[start + y.numel() :].eq(guard).all()


def pointwise(args, op, seed, offset):
    with np.errstate(divide="ignore", invalid="ignore"):
        data, expected = oracle(args, seed, sampler=sample, finite=False)
    held = [resident(x, offset) for x in data]
    base, y = resident(torch.full_like(expected, -516.25), offset)
    n = args["n"]
    op[((n + 127) // 128,)](*[v for _, v in held], y, n, XBLOCK=128)
    verify(base, offset, y)
    for ref, (buf, current) in zip(data, held, strict=True):
        verify(buf, offset, current)
        torch.testing.assert_close(current.cpu(), ref, rtol=0, atol=0)
    return y, expected


def wrapper(inputs, op, gold, offset):
    held = []
    bound = []
    for val in inputs:
        if torch.is_tensor(val):
            buf, x = resident(val, offset)
            held.append((val, buf, x))
            bound.append(x)
        else:
            bound.append(val)
    y = op(*bound)
    if type(y) in (tuple, list) and len(y) == 1:
        y = y[0]
    for ref, buf, current in held:
        verify(buf, offset, current)
        torch.testing.assert_close(current.cpu(), ref, rtol=0, atol=0)
    return y, gold


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("dest", type=Path)
    p.add_argument("suite", choices=("U02", "U03"))
    p.add_argument("--count", type=int, default=5)
    p.add_argument("--seed", type=int, default=320000)
    p.add_argument("--seconds", type=float)
    p.add_argument("--extended", action="store_true")
    p.add_argument(
        "--all-exports",
        action="store_true",
        help="Also run the secondary cosine loss export in the extended panel",
    )
    p.add_argument("--rectangular", action="store_true")
    p.add_argument("--only", type=int, nargs="+")
    a = p.parse_args()
    from benchmarks.field.extensions import extra

    assert (
        __debug__
        and torch.backends.mps.is_available()
        and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
    )
    if a.all_exports and (a.suite != "U03" or not a.extended):
        p.error("Use --all-exports with U03 --extended")
    secondary = {}
    additional = Counter()
    info = runtime_info(torch)
    torch.set_num_threads(1)
    start = time.monotonic()
    fails = Counter()
    passes = Counter()
    errors = Counter()
    rejected = []
    nonfinite = 0
    a.dest.parent.mkdir(parents=True, exist_ok=True)
    with torch.inference_mode(), use_compiler(), metalport.enable("mps") as state:
        ext = a.suite == "U03"
        compiled = {}
        if ext:
            rows = list(kernels())
        else:
            rows = list(triton())
            exports = json.loads((DATA / "exports.json").read_bytes())
            assert len(rows) == len(exports) == 200
            for i, (row, spec) in enumerate(zip(rows, exports)):
                check(
                    "import triton\nimport triton.language as tl\n" + row["src"],
                    spec["digest"],
                )
                compiled[i] = TritonKernel(spec)
        for j in range(a.count):
            seed = a.seed + j
            offset = 1 + seed % 15
            torch.manual_seed(seed)
            n = (11, 17, 23, 31, 33, 47, 59, 63)[j % 8]
            todo = (
                (
                    *inputs(n),
                    *recipes(n),
                    *(extra(n, a.rectangular) if a.extended else ()),
                )
                if ext
                else [(i, None, None) for i in range(200)]
            )
            for i, args, gold in todo:
                if a.only and i not in a.only:
                    continue
                try:
                    before = state.counts["compiler/llvm_metal"]
                    if ext:
                        if i not in compiled:
                            item = rows[i]
                            if len(item["options"]["functions"]) > 1:
                                from metalport.extension_ops import load_inline

                                cfg = item["options"]
                                mod = load_inline(
                                    cpp_sources=item["cpp"],
                                    cuda_sources=item["src"],
                                    **cfg,
                                )
                                compiled[i] = getattr(mod, cfg["functions"][0])
                                if a.all_exports:
                                    assert cfg["functions"] == [
                                        "cosine_similarity_cuda",
                                        "cosine_similarity_loss_cuda",
                                    ]
                                    secondary[i] = getattr(mod, cfg["functions"][1])
                            else:
                                compiled[i] = binding(item)
                        y, ref = wrapper(args, compiled[i], gold, offset)
                    else:
                        y, ref = pointwise(rows[i], compiled[i], seed * 211 + i, offset)
                    assert state.counts["compiler/llvm_metal"] > before and y.is_mps
                    actual = y.cpu()
                    nonfinite += int(not torch.isfinite(ref).all())
                    torch.testing.assert_close(
                        actual, ref, atol=3e-5, rtol=3e-5, equal_nan=True
                    )
                    errors[i] = max(
                        errors[i], float((actual - ref).abs().nan_to_num().max())
                    )
                    if i in secondary:
                        calls = state.counts["compiler/llvm_metal"]
                        loss, want = wrapper(
                            args, secondary[i], (1 - gold).mean(), offset
                        )
                        assert (
                            loss.is_mps and state.counts["compiler/llvm_metal"] > calls
                        )
                        torch.testing.assert_close(
                            loss.cpu(), want, atol=3e-5, rtol=3e-5
                        )
                        additional[i] += 1
                    passes[i] += 1
                except Exception as exc:
                    if fails[i] < 2:
                        rejected.append(
                            dict(
                                i=i,
                                seed=seed,
                                offset=offset,
                                width=n if ext else None,
                                message=str(exc)[:430],
                            )
                        )
                        print(i, seed, type(exc).__name__, str(exc)[:80], flush=True)
                    fails[i] += 1
            elapsed = time.monotonic() - start
            if j % 10 == 0:
                print(
                    j + 1, round(elapsed, 2), passes.total(), fails.total(), flush=True
                )
            if fails.total() > 150 or a.seconds and elapsed >= a.seconds:
                break
    assert info == runtime_info(torch)
    result = dict(
        software=info,
        suite=a.suite,
        extended=a.extended,
        only=a.only,
        rectangular=a.rectangular,
        secondary=additional,
        manifest=CUDA if ext else TRITON,
        seed=a.seed,
        samples=j + 1,
        elapsed_s=elapsed,
        implicit_fallback=False,
        failures=fails,
        passes=passes,
        max_abs=errors,
        examples=rejected,
        nonfinite_references=nonfinite,
    )
    a.dest.write_text(json.dumps(result, indent=2) + "\n")
    print(j + 1, passes.total(), fails.total(), len(passes))
    if fails:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
