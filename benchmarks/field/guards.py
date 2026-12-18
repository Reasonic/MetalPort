"""Cut each changed CUDA output short and check transactional rejection on MPS."""

import argparse
import json
import os
from collections import Counter
from pathlib import Path

import torch

import metalport
from benchmarks.field import held, numerical, oracles, reserve_checks
from benchmarks.field.corpus import LOCK, RESERVE
from benchmarks.field.numerical import compiled, cupy_kernel
from metalport.benchmark import runtime_info
from metalport.compiler import OffsetTable, use_compiler
from metalport.runtime import Unsupported


def cuts(inputs, expected):
    # A difference proves at least this element had to be written. Keep
    # the underlying allocation at its full length, reducing only the
    # visible view. Check the entire allocation after a failed dispatch.
    for j, result in expected.items():
        x = inputs[j]
        pairs = (
            enumerate(zip(x, result, strict=True))
            if type(x) is tuple
            else [(None, (x, result))]
        )
        for member, (before, after) in pairs:
            if torch.is_tensor(before):
                changed = (after.reshape(-1) != before.reshape(-1)).nonzero().flatten()
                if changed.numel():
                    yield j, member, int(changed[-1])


def probe(
    i, inputs, grid, block, shared, reserve, cupy, j, member, cut, offset, *, prepared=None
):
    op = compiled(i, reserve) if prepared is None else prepared.compiled
    guards = []

    def stage(x):
        if type(x) is tuple:
            return tuple(map(stage, x))
        if not torch.is_tensor(x):
            return x
        original = torch.full((x.numel() + offset + 8,), 71, dtype=x.dtype)
        original[offset:-8] = x.reshape(-1)
        owner = original.to("mps")
        guards.append((original, owner))
        return owner[offset:-8].view(x.shape)

    args = list(map(stage, inputs))
    if member is None:
        args[j] = args[j].reshape(-1)[:cut]
    else:
        args[j] = tuple(
            t[:cut] if idx == member else t for idx, t in enumerate(args[j])
        )
    reason = None
    try:
        for slot, base in op.pointer_outputs:
            args[slot] = OffsetTable(args[base], args[slot])
        if cupy:
            from metalport import cupy_ops as cp

            def wrap(x):
                if type(x) is tuple:
                    return tuple(map(wrap, x))
                return cp.asarray(x) if torch.is_tensor(x) else x

            launch = cupy_kernel(i, reserve) if prepared is None else prepared
            launch(
                grid, block, tuple(map(wrap, args)), shared_mem=shared
            )
        else:
            op.launch(grid, block, args, shared_mem=shared)
    except Unsupported as exc:
        reason = str(exc).splitlines()[0][:180]
    for original, owner in guards:
        if not torch.equal(original.view(torch.uint8), owner.cpu().view(torch.uint8)):
            raise AssertionError(f"buffer changed after {reason!r}")
    if not reason:
        raise AssertionError("accepted truncated output")
    return reason


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, default=850100)
    p.add_argument("--cupy", action="store_true")
    p.add_argument("--offset", type=int, default=8)
    a = p.parse_args()
    assert (
        __debug__
        and torch.backends.mps.is_available()
        and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
    )
    info = runtime_info(torch)
    torch.set_num_threads(1)
    rows = []
    with torch.inference_mode(), use_compiler(), metalport.enable("mps"):
        for reserve in (False, True):
            for variant in (0, 1):
                torch.manual_seed(a.seed + variant)
                for group in (
                    (held.probes, reserve_checks.probes)
                    if reserve
                    else (
                        numerical.probes,
                        numerical.layouts,
                        numerical.voxels,
                        oracles.operators,
                    )
                ):
                    for i, values, ref, grid, block, *extra in group(variant):
                        for slot, member, cut in cuts(values, ref):
                            row = dict(
                                reserve=reserve,
                                id=i,
                                variant=variant,
                                slot=slot,
                                member=member,
                                kept=cut,
                            )
                            try:
                                row["reason"] = probe(
                                    i,
                                    values,
                                    grid,
                                    block,
                                    extra[0] if extra else 0,
                                    reserve,
                                    a.cupy,
                                    slot,
                                    member,
                                    cut,
                                    a.offset,
                                )
                            except Exception as e:
                                row["failure"] = f"{type(e).__name__} {str(e)[:110]}"
                                print(row, flush=True)
                            rows.append(row)
                print(reserve, variant, len(rows), flush=True)
    assert info == runtime_info(torch)
    a.output.write_text(
        json.dumps(
            dict(
                software=info,
                seed=a.seed,
                cupy=a.cupy,
                offset=a.offset,
                panels=[LOCK, RESERVE],
                implicit_fallback=False,
                rows=rows,
            ),
            indent=2,
        )
        + "\n"
    )
    print(
        len({(v["reserve"], v["id"]) for v in rows}),
        Counter(r.get("reason") for r in rows).most_common(6),
    )
    assert len({(v["reserve"], v["id"]) for v in rows}) == 400
    if any("failure" in r for r in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
