"""Numerical probes for the caller-restored profiles, independent CPU outputs."""

import argparse
import json
import os
import struct
from math import comb
from pathlib import Path

import torch

import metalport
from benchmarks.cupy.callers import program
from benchmarks.cupy.context_checks import probes
from benchmarks.cupy.run import LOCK, cases, reason
from metalport import cupy_ops as cp
from metalport.benchmark import runtime_info
from metalport.compiler import use_compiler
from metalport.runtime import Unsupported


def packet(i, mode):
    # Construct packets by ranking the selected positions, independently
    # of the mask tables in the compiler inputs.
    k = 5 if mode and i == 13 else 4
    bits = 3 if k == 5 else 4
    mask_width = 13 if k == 5 else 11
    size = 13 if k == 5 else 12
    h = torch.tensor([[1.0]])
    for _ in range(4):
        h = torch.kron(h, torch.tensor([[1.0, 1.0], [1.0, -1.0]]))
    packets = []
    results = []
    for rank in range(2):
        scale = 0.25 * (rank + 1)
        masks = codes = 0
        result = torch.zeros(8, 16)
        for g in range(8):
            values = torch.randperm(16)[:k].sort().values.tolist()
            code = sum(comb(pos, j + 1) for j, pos in enumerate(values))
            masks |= code << (g * mask_width)
            for j, pos in enumerate(values):
                digit = (rank + g + j * 2) % ((1 << bits) - 1)
                codes |= digit << ((g * k + j) * bits)
                result[g, pos] = (digit - ((1 << (bits - 1)) - 1)) * scale
            if i == 168 and mode and g % 2:
                masks |= 1 << (88 + g)
                result[g] = h @ result[g] * 0.25
        packets.extend(
            masks.to_bytes(size, "little")
            + codes.to_bytes(28 - size, "little")
            + struct.pack("<f", -scale if k == 5 else scale)
        )
        results.append(result)
    return torch.tensor(packets, dtype=torch.uint8), torch.stack(results).mean(
        0
    ).flatten()


def launches(mode):
    n, t = (131, 9) if mode else (17, 5)
    kw = dict(n=n, bins=t)
    for i, defs, inputs, index, ref, grid, block in probes(n, t):
        yield i, kw, inputs, index, ref, grid, block
    for i in (13, 168):
        x, ref = packet(i, mode)
        yield i, {}, [x, torch.zeros_like(ref), 128, 32, 2, 0], 1, ref, (1,), (32,)
    batch = 8 if mode else 4
    rows, groups = 8, 2
    packed = torch.randint(0, 256, (rows, groups, 32), dtype=torch.uint8)
    s = torch.rand(rows, groups)
    z = torch.randn(rows, groups)
    x = torch.randn(batch, groups * 128)
    q = ((packed.int().unsqueeze(-1) >> (torch.arange(4) * 2)) & 3).reshape(
        rows, groups, 128
    )
    w = q * s[:, :, None] + z[:, :, None]
    ref = (x.double() @ w.flatten(1).double().T).float()
    yield (
        33,
        dict(batch=batch),
        [packed, s, z, x, torch.zeros_like(ref), rows, groups],
        4,
        ref,
        (2,),
        (128,),
    )
    a, b = torch.randn(n, 7), torch.randn(9, 7)
    left = a[:, None, :] * b.norm(dim=1)[None, :, None]
    right = b[None, :, :] * a.norm(dim=1)[:, None, None]
    theta = 2 * torch.atan2((left - right).norm(dim=-1), (left + right).norm(dim=-1))
    ref = 1.0 - theta / torch.pi
    if mode:
        ref *= a.norm(dim=1)[:, None] * b.norm(dim=1)
    yield (
        60,
        dict(multiply=mode),
        [a, b, torch.zeros_like(ref), n, 9, 7],
        2,
        ref,
        ((n + 7) // 8, 2),
        (8, 8),
    )
    # One warp, one visit. Keep each output lane on its original owner.
    I = torch.int32
    visits = torch.tensor([0, 1, 0, -1, 0, 0, 0, 32, 0, -1], dtype=I)
    pred = torch.zeros(82, dtype=I)
    pred[80] = 1 + int(mode)
    pred[14] = 1
    pred[15] = 1
    pred[10:14].view(torch.float32).copy_(torch.tensor([0.2, 0.0, 0.8, 0.0]))
    if mode:
        pred[20] = 1
        pred[34] = 1
    nums = (torch.arange(32) + 0.5) / 32.0
    planes = torch.tensor([0x55555555, 0x11111111], dtype=I)
    before = torch.arange(128, dtype=I) + 200
    graph = torch.arange(32, dtype=I)
    ref = before.clone()
    hits = (graph % 2 == 0) & (nums > 0.2) & (nums < 0.8)
    if mode:
        hits |= graph % 4 == 0
    ref[:32][hits] = graph[hits]
    yield (
        72,
        {},
        [
            visits,
            torch.tensor([0, 1], dtype=I),
            graph,
            pred,
            planes,
            nums,
            before,
            torch.zeros_like(before),
            32,
            1,
            0,
        ],
        7,
        ref,
        (1,),
        (32,),
    )


def map_tensors(v, fn):
    if isinstance(v, tuple):
        return tuple(map_tensors(x, fn) for x in v)
    return fn(v) if torch.is_tensor(v) else v


def execute(i, kw, inputs, index, ref, grid, block, shared=0, *, state):
    kw = kw.copy()
    snapshot = kw.pop("snapshot", False)
    repair = kw.pop("repair_sort", False)
    code, options = program(i, **kw)
    if snapshot:
        from benchmarks.cupy.recovery import snapshot_solver

        assert i == 5
        code = snapshot_solver(code)
    if repair:
        assert i == 104
        from benchmarks.cupy.recovery import repair_sort

        code = repair_sort(code)
    k = cp.RawKernel(code, cases()[i]["name"], options=options)
    k.compile()
    tensors = [map_tensors(v, lambda x: x.to("mps")) for v in inputs]
    before = state.counts["compiler/llvm_metal"]
    bound = [map_tensors(v, cp.asarray) for v in tensors]
    if i in (56, 177):
        bound[1] = cp.linear_texture(bound[1], normalized=False)
        bound[2] = cp.linear_texture(bound[2], normalized=True)
    try:
        k(grid, block, tuple(bound), shared_mem=shared)
    except Unsupported:
        # A rejected launch must discard all staged writes.
        for j, v in enumerate(tensors):
            torch.testing.assert_close(
                map_tensors(v, lambda x: x.cpu()), inputs[j], rtol=0, atol=0
            )
        raise
    indices = (index,) if type(index) is int else index
    assert state.counts["compiler/llvm_metal"] == before + 1
    for j, v in enumerate(tensors):
        if j not in indices:
            torch.testing.assert_close(
                map_tensors(v, lambda x: x.cpu()), inputs[j], rtol=0, atol=0
            )
    out = map_tensors(
        tensors[index] if type(index) is int else tuple(tensors[j] for j in index),
        lambda x: x.cpu(),
    )
    tol = 0 if i in (7, 30, 64, 172, 187) else 3e-5
    torch.testing.assert_close(out, ref, atol=tol, rtol=tol)
    if isinstance(ref, tuple):
        return max((x - y).abs().max().item() for x, y in zip(out, ref, strict=True))
    return (out - ref).abs().max().item()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    dest = parser.parse_args().dest
    if (
        not __debug__
        or os.getenv("PYTORCH_ENABLE_MPS_FALLBACK") != "0"
        or not torch.backends.mps.is_available()
    ):
        parser.error("Requires MPS and assertions with fallback disabled")
    rows = []
    with torch.inference_mode(), use_compiler(), metalport.enable("mps") as state:
        for mode in (False, True):
            torch.manual_seed(237000 + mode)
            from benchmarks.cupy.block_checks import blocks
            from benchmarks.cupy.double_checks import doubles
            from benchmarks.cupy.extended_checks import extra, wide_launches
            from benchmarks.cupy.image_checks import images
            from benchmarks.cupy.table_checks import tables

            for i, kw, *args in (
                *wide_launches(mode),
                *extra(mode),
                *launches(mode),
                *tables(mode),
                *blocks(mode),
                *images(mode),
                *doubles(mode),
            ):
                try:
                    row = dict(passed=True, error=execute(i, kw, *args, state=state))
                except Exception as e:
                    row = dict(passed=False, reason=reason(e))
                    if (
                        i == 104
                        and not kw
                        and isinstance(e, Unsupported)
                        and "out of bounds" in str(e)
                    ):
                        row["expected_rejection"] = True
                    else:
                        print(i, str(e)[:240])
                rows.append(
                    dict(
                        id=i,
                        variant=int(mode),
                        config=kw,
                        grid=args[3],
                        block=args[4],
                        shared_bytes=args[5] if len(args) > 5 else 0,
                        **row,
                    )
                )
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(
        json.dumps(
            dict(
                software=runtime_info(torch),
                manifest=LOCK,
                implicit_fallback=False,
                rows=rows,
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    print(sum(r["passed"] for r in rows), len(rows))
    assert [(r["id"], r["variant"]) for r in rows if not r["passed"]] == [
        (104, 0),
        (104, 1),
    ]
    assert all(r["passed"] or r.get("expected_rejection") for r in rows)
