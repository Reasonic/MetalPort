"""Cross-check binary64 specializations and integer data movement using the panels' FP32 input and output controls."""

import argparse
import json
import os
from collections import Counter
from functools import lru_cache
from pathlib import Path

import torch

import metalport
from benchmarks.field import held, numerical, oracles, reserve_checks
from benchmarks.field.corpus import LOCK, RESERVE, cases, source
from benchmarks.field.run import compile_entry
from metalport import cupy_ops as cp
from metalport.benchmark import runtime_info
from metalport.compiler import OffsetTable, use_compiler

# Positions in the frozen panels. CPU tensor expectations for these
# launches are copies, fills, gathers, permutations and zero padding.
# Selection by data needs a fresh CPU decision after quantization.
MOVES = [
    [
        5,
        7,
        8,
        18,
        25,
        27,
        36,
        43,
        47,
        48,
        51,
        61,
        64,
        78,
        84,
        87,
        88,
        99,
        102,
        108,
        129,
        130,
        136,
        145,
        149,
        160,
        166,
        174,
        177,
        181,
        186,
        188,
        189,
        194,
    ],
    [
        0,
        3,
        4,
        6,
        9,
        13,
        19,
        22,
        23,
        28,
        33,
        37,
        39,
        53,
        54,
        57,
        59,
        60,
        62,
        63,
        64,
        69,
        72,
        73,
        74,
        78,
        82,
        83,
        84,
        98,
        101,
        107,
        112,
        115,
        122,
        127,
        131,
        132,
        136,
        141,
        144,
        150,
        152,
        175,
        178,
        187,
        191,
    ],
]


def encode(x):
    # Preserve integral indexes and exact zeros while giving fractional
    # activations a signed integer payload with more than one bit.
    return torch.where(x == x.trunc(), x, (x * 1024).round()).to(torch.int32)


def integer_selection(i, reserve, values, outputs):
    if not reserve and i == 51:
        # Strict comparison keeps the first equal value.
        x, pool = map(encode, values[4:6])
        outputs[7] = torch.zeros_like(pool).scatter(
            -1, pool.argmax(-1, keepdim=True), x[..., None]
        )
    elif not reserve and i == 102:
        attention, bias, lens = values[:3]
        allowed = (encode(bias[:, 0]) > values[-1]) & (
            torch.arange(bias.size(-1)) < lens[:, None, None]
        )
        outputs[0] = encode(attention).masked_fill(~allowed.any(-1)[..., None, None], 0)
    elif reserve and i == 23:
        # The 512 lanes reduce in descending strides to four winners.
        # Resolve ties in tree order, then in lane order for those four.
        a = encode(values[0])
        width = a.size(1)
        lanes = torch.arange(512) % width
        winner = lanes.expand(a.size(0), -1).clone()
        for start in range(512, width, 512):
            other = torch.arange(start, min(width, start + 512))
            left = winner[:, : len(other)]
            left.copy_(torch.where(a.gather(1, left) < a[:, other], other, left))
        for step in (256, 128, 64, 32, 16, 8, 4):
            if width > step:
                left, right = winner[:, :step], winner[:, step : step * 2]
                winner = torch.where(
                    a.gather(1, left) < a.gather(1, right), right, left
                )
        finalists = winner[:, : min(4, width)]
        best = finalists.gather(1, a.gather(1, finalists).argmax(1, keepdim=True))
        outputs[1] = torch.zeros_like(a).scatter(1, best, 1)


@lru_cache(None)
def bind(i, reserve, integer):
    item = cases(reserve)[i]
    types = ["int" if integer else "double"] * len(item["types"])
    name = item["name"] + "<" + ",".join(types) + ">"
    op = cp.RawModule(code=source(item), name_expressions=(name,)).get_function(name)
    return op, compile_entry(dict(item, types=types))


def execute(i, reserve, values, outputs, grid, block, shared=0, *, integer=False):
    op, plan = bind(i, reserve, integer)
    checked = []
    if integer:
        integer_selection(i, reserve, values, outputs)
    if not integer and not reserve and i == 87:
        # This key layout uses a 16-byte innermost packet (two doubles).
        b, h, _, s, d = values[5:10]
        key = values[2].reshape(b, h, d // 2, s, 2)
        ref = torch.nn.functional.pad(key[values[4]], (0, 0, 0, 2))
        values[0] = torch.zeros_like(ref)
        values[2] = key
        outputs[0] = ref
    if not integer and reserve and i in (22, 57):
        # The literal indexes uint4 packets and assumes 8 elements per
        # packet for every non-float type. This copies only a prefix with
        # T=double. Check the addresses and untouched suffix exactly.
        _, data, h, d, s, limit = values
        words = d * 2
        packets = d // 8
        src = torch.cat([data.flatten(2), data.flatten(2)], dim=-1)
        dst = torch.zeros((2, h, limit * words), dtype=torch.int32)
        flat = src[:, :, : s * packets * 4].reshape(2, h, s, packets, 4)
        target = dst.clone()
        if i == 22:
            packet_view = target[:, :, : limit * packets * 4].view(
                2, h, packets, limit, 4
            )
            packet_view[:, :, :, :s, :] = flat.transpose(2, 3)
        else:
            target[:, :, : s * packets * 4] = flat.flatten(2)
        values[:2] = [dst, src]
        outputs[0] = target

    def convert(x, ref, kind, changed):
        if type(x) is tuple:
            return tuple(
                convert(a, b, "i32" if integer else "i64", changed)
                for a, b in zip(x, ref, strict=True)
            )
        if not torch.is_tensor(x):
            if integer and kind == "i32" and type(x) is float:
                return int(encode(torch.tensor(x)))
            return x
        if integer and kind == "i32" and x.dtype == torch.float32:
            assert torch.isfinite(x).all()
            x, ref = encode(x), encode(ref) if ref.is_floating_point() else ref
        promote = not integer and x.dtype == torch.float32 and kind == "i64"
        data = x.double().view(torch.int64) if promote else x
        expect = ref.double() if promote else ref
        buf = data.to("mps")
        checked.append((buf, expect, changed))
        return buf

    args = [
        convert(x, outputs.get(j, x), kind, j in outputs)
        for j, (x, (_, kind)) in enumerate(zip(values, plan.parameters, strict=True))
    ]
    for slot, base in plan.pointer_outputs:
        args[slot] = OffsetTable(args[base], args[slot])

    def wrap(x):
        if type(x) is tuple:
            return tuple(map(wrap, x))
        return cp.asarray(x) if torch.is_tensor(x) else x

    op(grid, block, tuple(map(wrap, args)), shared_mem=shared)
    max_error = 0.0
    for buf, want, changed in checked:
        got = buf.cpu().view(want.dtype)
        tol = 3e-5 if changed and want.is_floating_point() else 0.0
        torch.testing.assert_close(got, want, atol=tol, rtol=tol)
        if changed:
            max_error = max(
                max_error, float((got.double() - want.double()).abs().max())
            )
    return max_error


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("output", type=Path)
    p.add_argument("--seed", type=int, default=850100)
    p.add_argument("--count", type=int, default=2)
    p.add_argument("--moves", action="store_true")
    p.add_argument("--only", nargs="+")
    a = p.parse_args()
    assert (
        __debug__
        and torch.backends.mps.is_available()
        and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
    )
    torch.set_num_threads(1)
    info = runtime_info(torch)
    passed, failed, errors = Counter(), Counter(), Counter()
    details = {}
    with torch.inference_mode(), use_compiler(), metalport.enable("mps") as state:
        for reserve in [False, True]:
            rows = cases(reserve)
            for j in range(a.count):
                torch.manual_seed(a.seed + j)
                for fun in (
                    (held.probes, reserve_checks.probes)
                    if reserve
                    else (
                        numerical.probes,
                        numerical.layouts,
                        numerical.voxels,
                        oracles.operators,
                    )
                ):
                    for i, *args in fun(j % 2):
                        key = f"{int(reserve)}/{i}"
                        if a.moves and i not in MOVES[reserve]:
                            continue
                        if not rows[i]["types"] or a.only and key not in a.only:
                            continue
                        start = state.counts["compiler/llvm_metal"]
                        try:
                            err = execute(i, reserve, *args, integer=a.moves)
                            assert state.counts["compiler/llvm_metal"] == start + 1
                            passed[key] += 1
                            errors[key] = max(errors[key], err)
                        except Exception as exc:
                            if key not in details:
                                details[key] = [rows[i]["name"], str(exc)[:295]]
                                print(key, rows[i]["name"], str(exc)[:76], flush=True)
                            failed[key] += 1
                if j % 20 == 0:
                    print(reserve, j + 1, passed.total(), failed.total(), flush=True)
    assert info == runtime_info(torch)
    d = dict(
        software=info,
        integer=a.moves,
        panels=[LOCK, RESERVE],
        seed=a.seed,
        count=a.count,
        only=a.only,
        implicit_fallback=False,
        passed=passed,
        failed=failed,
        errors=errors,
        details=details,
    )
    a.output.write_text(json.dumps(d, indent=2, allow_nan=False) + "\n")
    print(len(passed), passed.total(), failed.total(), len(failed))
    if failed:
        raise SystemExit(1)
    if not a.only:
        selected = {
            f"{int(h)}/{i}"
            for h in (False, True)
            for i, r in enumerate(cases(h))
            if r["types"] and (not a.moves or i in MOVES[h])
        }
        assert set(passed) == selected and len(passed) == (81 if a.moves else 274)
        for k, total in passed.items():
            assert total == a.count * (3 if k == "1/58" else 1)


if __name__ == "__main__":
    main()
