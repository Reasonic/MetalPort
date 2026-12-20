"""Launch verified entries from the field panel against independent CPU references."""

import argparse
import json
import os
from functools import lru_cache
from pathlib import Path

import torch

import metalport
from benchmarks.cupy.run import reason
from benchmarks.field.corpus import LOCK, RESERVE, cases
from benchmarks.field.run import compile_entry
from metalport.benchmark import runtime_info
from metalport.compiler import OffsetTable, use_compiler

I32 = torch.int32
L = torch.int64
B = torch.uint8


def probes(large):
    n, w = large[:2] if isinstance(large, tuple) else (37, 17) if large else (9, 5)
    dim = ((n + 31) // 32,), (32,)
    data = torch.randint(256, (n, w), dtype=B)
    fill = torch.randint(256, (w,), dtype=B)
    indices = torch.randperm(n, dtype=I32)
    rows = torch.randperm(n, dtype=I32)
    blank = torch.zeros(n, w + 1, dtype=B)
    gold = blank.clone()
    gold[indices, :w] = data[rows]
    yield 4, [blank, data, w + 1, w, indices, rows, n, w], {0: gold}, *dim
    gold[indices, :w] = fill
    yield 53, [blank, n, w + 1, indices, fill, w], {0: gold}, *dim
    gold[indices, :w] = data
    yield 77, [blank, data, indices, w + 1, w], {0: gold}, (n,), (1,)
    yield 79, [torch.zeros_like(data), fill, w, n], {0: fill.repeat(n, 1)}, *dim
    x = torch.randint(-128, 128, (16, 16), dtype=torch.int8)
    yield 6, [torch.zeros_like(x), x, 16, 16], {0: x.T}, (2, 4), (8, 4), 32
    d = torch.randn(n, dtype=torch.float64)
    for idx, expected in ((10, d * 0.037), (26, d + 0.037)):
        yield idx, [0.037, d.view(L), n], {1: expected.view(L)}, *dim
    x, y = torch.randn(2, n)
    mask = x > 0
    yield (
        27,
        [x, mask, y, mask.long().cumsum(0) - 1, n, torch.zeros_like(x)],
        {5: x.masked_scatter(mask, y)},
        *dim,
    )
    h = 3 if large else 2
    a = torch.randn(h, 2, w)
    b = torch.randn(h, 2, w + 1)
    offsets = torch.full((h * 2,), -1, dtype=L)
    yield (
        80,
        [a, b, offsets, offsets.clone(), 2, h * 2, w, 2 * w, w + 1, 2 * (w + 1)],
        {2: torch.arange(2 * h) * w, 3: torch.arange(2 * h) * (w + 1)},
        (1,),
        (32,),
    )
    ids = torch.randint(0, h, (n,), dtype=I32).sort().values
    a = torch.full((h,), -1, dtype=I32)
    b = a.clone()
    for j in range(h):
        positions = (ids == j).nonzero().flatten()
        if len(positions):
            a[j] = positions[0]
            b[j] = positions[-1] + 1
    yield (
        121,
        [torch.full_like(a, -1), torch.full_like(b, -1), ids, n],
        {0: a, 1: b},
        *dim,
    )
    words = torch.randint(1 << 30, (n, 4), dtype=I32)
    from functools import reduce
    from operator import xor

    words[-1, -1] = 0x1E3779B9 - (1 << 31) ^ reduce(xor, words.flatten()[:-1].tolist())
    yield (
        138,
        [words, n, torch.zeros(1, dtype=I32)],
        {2: torch.tensor([0x1E3779B9 - (1 << 31)], dtype=I32)},
        (1,),
        (1,),
    )
    value, loc = torch.randn(n, w).sort(dim=1)
    counts = torch.arange(n) % (w + 1)
    counts[-1] = w
    center = torch.zeros(n, 2, dtype=L)
    result = torch.empty(n)
    for j, c in enumerate(counts.tolist()):
        if c == w:
            center[j] = -1
            result[j] = -80.0
        else:
            mid = [(w - c - 1) // 2, (w - c) // 2]
            center[j] = loc[j, mid]
            result[j] = value[j, mid].mean()
    yield (
        139,
        [
            value,
            loc,
            counts,
            torch.zeros_like(center),
            torch.zeros(n),
            False,
            n,
            w,
            w,
            2.0,
            -80.0,
        ],
        {3: center, 4: result},
        *dim,
    )
    x = torch.randn(2, h, 3, w)
    y = torch.randn(2, h, 6, w * 2)
    for forward in (0, 1):
        expected = (
            {9: y + 0.5 * x.repeat_interleave(2, -1).repeat_interleave(2, -2)}
            if forward
            else {1: x + 0.5 * y.reshape(2, h, 3, 2, w, 2).sum((3, 5))}
        )
        yield (
            150,
            [y.numel(), x, w, 3, h, 2, 2, forward, 0.5, y],
            expected,
            ((y.numel() + 63) // 64,),
            (64,),
        )
    yield 160, [n, torch.ones(n)], {1: torch.zeros(n)}, (2,), (8,)


def layouts(large):
    b, h, s, d = (
        large[2:]
        if isinstance(large, tuple)
        else (2, 3, 7 if large else 3, 64 if large else 32)
    )
    compressed = torch.randint(-128, 128, (b, h, d // 32, s, 32), dtype=torch.int8)
    unpack = compressed.permute(0, 3, 1, 2, 4).reshape(b * s, h * d)
    col = unpack.reshape(b * s, -1, 32).transpose(0, 1).contiguous()
    yield (
        196,
        [torch.zeros_like(col), compressed, b, s, h, d, None, None, b * s, s * d],
        {0: col},
        (s, b),
        (d // 4, h),
    )
    mapping = torch.arange(b * s, dtype=I32) - 1
    for i in (164, 175):
        ref = col[:, 1:].contiguous() if i == 164 else unpack[1:].contiguous()
        args = [
            torch.zeros_like(ref),
            compressed,
            mapping,
            b * s - 1,
            b,
            s,
            h,
            d,
            None,
            None,
            s * d,
        ]
        if i == 175:
            args.append(h * d)
        yield i, args, {0: ref}, (s, b), (d // 4, h)
    k = torch.randn(b, h, d // 4, s, 4)
    v = torch.randn(b, h, s, d)
    flip = torch.arange(b - 1, -1, -1, dtype=I32)
    kref = torch.nn.functional.pad(k[flip], (0, 0, 0, 2))
    vref = torch.nn.functional.pad(v[flip], (0, 0, 0, 2))
    yield (
        87,
        [
            torch.zeros_like(kref),
            torch.zeros_like(vref),
            k,
            v,
            flip,
            b,
            h,
            s + 2,
            s,
            d,
            b,
            0,
        ],
        {0: kref, 1: vref},
        (3,),
        (64,),
    )
    # The upstream cache transpose moves only uint4 packets. Test one
    # batch and head, with untouched padding at both the row and tail.
    count = d // 16
    data = torch.randint(1 << 20, (s, count, 4), dtype=I32)
    ref = torch.zeros(count, s + 2, 4, dtype=I32)
    ref[:, :s] = data.transpose(0, 1)
    yield (
        181,
        [torch.zeros_like(ref), data, None, 1, d, s, s + 2, s],
        {0: ref},
        (((s + 2) * count + 63) // 64, 1, 1),
        (64,),
    )


def voxels(large, *, invalid=False):
    m = 5 if large else 4
    points = torch.rand(4, m)
    points[:, 0] += torch.arange(4)
    occupied = torch.ones(4, dtype=I32)
    ref = torch.zeros(4, 2, m)
    ref[:, 0] = points
    yield (
        101,
        [
            4,
            points,
            torch.tensor([4], dtype=I32),
            0.0,
            4.0,
            0.0,
            1.0,
            0.0,
            1.0,
            1.0,
            1.0,
            1.0,
            1,
            4,
            m,
            2,
            torch.zeros_like(occupied),
            torch.zeros_like(ref),
        ],
        {16: occupied, 17: ref},
        (1,),
        (4,),
    )
    count = torch.tensor([0, 0, 2, 0], dtype=I32)
    raw = torch.randn(4, 3, m)
    ref = torch.zeros_like(raw)
    ref[0, :2] = raw[2, :2]
    xyz = torch.zeros(4, 4, dtype=I32)
    xyz[0, 2] = 1
    yield (
        172,
        [
            1,
            count,
            raw,
            2,
            2,
            torch.zeros(1, dtype=I32),
            4,
            3,
            m,
            torch.zeros_like(ref),
            torch.zeros(4, dtype=I32),
            torch.zeros_like(xyz),
        ],
        {
            5: torch.ones(1, dtype=I32),
            9: ref,
            10: torch.tensor([2, 0, 0, 0], dtype=I32),
            11: xyz,
        },
        (1,),
        (4,),
    )
    for i, width in ((65, 4), (159, 5)):
        n = 32 if large else 16
        xyz = torch.randint(4, (4, 4), dtype=I32)
        vals = torch.randn(4, n, width)
        params = torch.tensor([4], dtype=I32)
        count = torch.tensor([2, 6, n, 3], dtype=I32)
        # TensorRT's five-feature branch addresses component warp_size+5
        # when asked for 11 outputs. Retain that unsafe case as a negative test.
        out_width = 11 if invalid and width == 5 else 10
        ref = torch.zeros(4, n, out_width)
        for j, num in enumerate(count.tolist()):
            row = vals[j, :num]
            coords = row[:, :3]
            ref[j, :num] = torch.cat(
                [row, coords - coords.mean(0), coords - xyz[j, [3, 2, 1]] - 0.5], dim=1
            )[:, :out_width]
        yield (
            i,
            [
                1,
                4,
                vals,
                count,
                xyz,
                params,
                1.0,
                1.0,
                1.0,
                0.0,
                0.0,
                0.0,
                out_width,
                n,
                4,
                torch.zeros_like(ref),
            ],
            {5: params, 15: ref},
            (1,),
            (4 * n,),
        )


@lru_cache(maxsize=400)
def compiled(i, reserve=False):
    return compile_entry(cases(reserve)[i])


@lru_cache(maxsize=400)
def cupy_kernel(i, reserve):
    from benchmarks.field.corpus import source
    from metalport import cupy_ops as cp

    row = cases(reserve)[i]
    name = row["name"]
    if row["types"]:
        name += "<" + ",".join(row["types"]) + ">"
    return cp.RawModule(code=source(row), name_expressions=(name,)).get_function(name)


def execute(i, inputs, outputs, grid, block, shared=0, *, reserve=False, cupy=False):
    k = compiled(i, reserve)
    op = cupy_kernel(i, reserve) if cupy else None
    return check_launch(k, op, inputs, outputs, grid, block, shared)


def check_launch(k, op, inputs, outputs, grid, block, shared=0):
    """Check a prepared kernel without looking up the CUDA source."""

    def move(x):
        if type(x) is tuple:
            return tuple(map(move, x))
        return x.to("mps") if torch.is_tensor(x) else x

    buffers = list(map(move, inputs))
    bound = list(buffers)
    for slot, base in k.pointer_outputs:
        bound[slot] = OffsetTable(buffers[base], buffers[slot])
    if op is not None:
        from metalport import cupy_ops as cp

        def wrap(x):
            if type(x) is tuple:
                return tuple(map(wrap, x))
            return cp.asarray(x) if torch.is_tensor(x) else x

        op(grid, block, tuple(map(wrap, bound)), shared_mem=shared)
    else:
        k.launch(grid, block, bound, shared_mem=shared)
    errors = []
    for j, x in enumerate(buffers):
        if type(x) is tuple:
            for a, b in zip(x, outputs.get(j, inputs[j]), strict=True):
                if b is None:
                    assert a is None
                else:
                    torch.testing.assert_close(a.cpu(), b)
                    if j in outputs:
                        errors.append(float((a.cpu() - b).abs().max()))
            continue
        if not torch.is_tensor(x):
            continue
        ref = outputs.get(j, inputs[j])
        tol = 3e-5 if j in outputs and x.dtype == torch.float32 else 0
        y = x.cpu()
        torch.testing.assert_close(y, ref, atol=tol, rtol=tol)
        if j in outputs:
            # Identical signed infinities are valid in masked outputs.
            # assert_close above still rejects NaNs and unequal infinities.
            delta = (y.double() - ref.double()).abs()
            errors.append(float(delta.masked_fill(y == ref, 0).max()))
    for slot, base in k.pointer_outputs:
        length = inputs[base].size(-1)
        result = torch.stack(bound[slot].members(length)).cpu()
        torch.testing.assert_close(result, inputs[base].view(-1, length))
    return max(errors)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--seed", type=int, default=850100)
    parser.add_argument("--reserve", action="store_true")
    parser.add_argument("--cupy", action="store_true")
    args = parser.parse_args()
    from benchmarks.field import held, oracles, reserve_checks

    assert (
        __debug__
        and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
        and torch.backends.mps.is_available()
    )
    torch.set_num_threads(1)
    rows = []
    software = runtime_info(torch)
    with torch.inference_mode(), use_compiler(), metalport.enable("mps") as state:
        for variant in (0, 1):
            torch.manual_seed(args.seed + variant)
            for group in (
                (held.probes, reserve_checks.probes)
                if args.reserve
                else (probes, layouts, voxels, oracles.operators)
            ):
                for i, values, ref, grid, block, *extra in group(variant):
                    row = dict(
                        id=i, variant=variant, outputs=list(ref), grid=grid, block=block
                    )
                    before = state.counts["compiler/llvm_metal"]
                    try:
                        error = execute(
                            i,
                            values,
                            ref,
                            grid,
                            block,
                            *extra,
                            reserve=args.reserve,
                            cupy=args.cupy,
                        )
                        assert state.counts["compiler/llvm_metal"] == before + 1
                        row.update(passed=True, error=error)
                    except Exception as e:
                        print(i, type(e).__name__, str(e)[:180], flush=True)
                        row.update(passed=False, reason=reason(e))
                    rows.append(row)
            if args.reserve:
                continue
            i, values, ref, grid, block = list(voxels(variant, invalid=True))[-1]
            from metalport.runtime import Unsupported

            try:
                execute(i, values, ref, grid, block, cupy=args.cupy)
            except Unsupported as exc:
                assert "shared-memory hazard" in str(exc)
                rows.append(
                    dict(
                        id=i,
                        variant=variant,
                        negative=True,
                        passed=True,
                        reason=reason(exc),
                    )
                )
            else:
                raise AssertionError("invalid shared feature write accepted")
    assert software == runtime_info(torch)
    args.dest.parent.mkdir(parents=True, exist_ok=True)
    args.dest.write_text(
        json.dumps(
            dict(
                manifest=RESERVE if args.reserve else LOCK,
                software=software,
                cupy=args.cupy,
                implicit_fallback=False,
                rows=rows,
                seed=args.seed,
            ),
            indent=2,
            allow_nan=False,
        )
        + "\n"
    )
    print(sum(r["passed"] for r in rows), len(rows))
    if not all(r["passed"] for r in rows):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
