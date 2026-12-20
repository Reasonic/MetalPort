"""Differential and fault-injection tests for CUDA 12.6 device functions.

Generate original PTX with --emit, assemble offline with ptxas, and run
the cubins alongside the unchanged field inputs. No source correction,
CUDA driver, model downloads or embedded PTX are needed on the test Mac.
"""

import argparse
import json
import os
from pathlib import Path
import random
import struct
import tempfile

import numpy as np
import torch

import metalport
from metalport import cupy_ops as cp
from metalport.benchmark import runtime_info
from metalport.compiler import sass, use_compiler
from metalport.runtime import Unsupported
from benchmarks.compatibility.fetch import digest
from .binary import launch, prepare
from . import directed_fma

WIDTHS = (2**32 + 17, 2**40, 2**55 + 67, 2**62 - 1)
MASK = (1 << 64) - 1
SEED = 123456
LANES = 256
EDGES = (
    0,
    1,
    127,
    0x7FFFFF,
    0x800000,
    0x800001,
    0x3F000000,
    0x3F800000,
    0x40000000,
    0x40400000,
    0x41100000,
    0x7F7FFFFF,
    0x7F800000,
    0x7FC00000,
    0x7F800001,
)
EDGES += tuple(i | 0x80000000 for i in EDGES)


def sources():
    for dtype in ("u64", "s64", "f32"):
        for op in ("div", "rem") if dtype != "f32" else ("div.rn",):
            name = op.split(".")[0] + "_" + dtype + "_linear"
            width = 4 if dtype == "f32" else 8
            yield (
                name,
                f""".version 8.5
.target sm_89
.address_size 64
.visible .entry {name}(.param .u64 a,.param .{dtype} b,.param .u64 output)
{{
.reg .u32 %r<2>;
.reg .u64 %d<9>;
.reg .{dtype} %x<5>;
mov.u32 %r0,%tid.x;
ld.param.u64 %d1,[a];
ld.param.{dtype} %x2, [b];
ld.param.u64 %d3, [output];
mad.wide.u32 %d5, %r0, {width}, %d1; ld.global.{dtype} %x1, [%d5];
{op}.{dtype} %x3, %x1, %x2;
mad.wide.u32 %d8, %r0, {width}, %d3;
st.global.{dtype} [%d8], %x3;
ret;
}}
""",
            )


def signed(x):
    return ((x + (1 << 63)) & MASK) - (1 << 63)


def vec(rng, d, sign):
    x = [
        0,
        1,
        -1,
        d,
        d - 1,
        d + 1,
        -d - 1,
        -d,
        -d + 1,
        1 << 63,
        (1 << 63) - 1,
        (1 << 63) + 1,
        MASK - 1,
        MASK,
    ]
    limit = (1 << 63) - 1 if sign else MASK
    for mult in [
        2,
        3,
        4,
        7,
        31,
        256,
        65537,
        limit // abs(d),
        limit // abs(d) - 1,
        rng.randint(0, limit // abs(d)),
    ]:
        for j in (0, 1, 2, -1, -2):
            x.extend((mult * d + j, -mult * d + j))
    x.extend(rng.getrandbits(64) for _ in range(256 - len(x)))
    if sign:
        x = list(map(signed, x))
        if d == -1:
            x = [a + 1 if a == -(1 << 63) else a for a in x]
    else:
        x = [a & MASK for a in x]
    q = [(abs(a) // abs(d)) * (-1 if (a < 0) != (d < 0) else 1) for a in x]
    rem = [a - b * d for a, b in zip(x, q)]
    return [
        torch.tensor(list(map(signed, vals)), dtype=torch.int64) for vals in (x, q, rem)
    ]


def divisors(rng, sign, count):
    for i in range(count):
        bits = 1 + i % 64
        b = (i // 64) % 8
        m = (1 << bits) - 1
        if b == 0:
            d = m
        elif b == 1:
            d = 1 << (bits - 1)
        elif b == 2:
            d = ((1 << (bits - 1)) + 1) & MASK
        elif b == 3:
            d = max(1, m - 1)
        elif b == 4:
            d = max(1, m - rng.getrandbits(min(bits, 11)))
        elif b == 5:
            d = (1 << (bits - 1)) + rng.getrandbits(min(bits - 1, 17))
        else:
            d = rng.randint((m + 1) // 2, m)
        if i >= 512 and b < 4:
            d = rng.randint((m + 1) // 2, m)
        if sign:
            d = signed(d)
            if rng.randrange(2) and d != -(1 << 63):
                d = -d
        yield d


def check_integers(ops, count, seed=SEED):
    results = {}
    for dtype in ("u64", "s64"):
        rng = random.Random(seed)
        for j, d in enumerate(divisors(rng, dtype == "s64", count)):
            x, q, r = vec(rng, d, dtype == "s64")
            a = cp.asarray(x.to("mps"))
            for key, expected in (("div", q), ("rem", r)):
                op = ops[f"{key}_{dtype}_linear"]
                y = torch.zeros_like(x, device="mps")
                op((1,), (len(x),), (a, signed(d), cp.asarray(y)))
                got = y.cpu()
                if not torch.equal(got, expected):
                    i = int((got != expected).nonzero()[0, 0])
                    raise AssertionError(
                        (dtype, key, j, d, int(x[i]), int(got[i]), int(expected[i]))
                    )
            if (j + 1) % 8192 == 0:
                print(dtype, j + 1, flush=True)
        results[dtype] = count * LANES * 2
    return results


def compare(got, expected):
    # Require the same signed zero and infinities. A NaN may differ
    # only in sign or payload.
    diff = (got.view(np.uint32) != expected.view(np.uint32)) & ~(
        np.isnan(got) & np.isnan(expected)
    )
    if np.any(diff):
        i = np.flatnonzero(diff)[0]
        raise AssertionError(
            (i, hex(int(got.view(np.uint32)[i])), hex(int(expected.view(np.uint32)[i])))
        )


def check_floats(op, count, seed=SEED):
    rng = np.random.default_rng(seed)
    divisors = EDGES + tuple(rng.integers(0, 2**32, size=count).tolist())
    for j, d in enumerate(divisors):
        words = rng.integers(0, 2**32, size=LANES, dtype=np.uint32)
        words[: len(EDGES)] = EDGES
        x = words.view(np.float32)
        den = np.array([d], dtype=np.uint32).view(np.float32)[0]
        with np.errstate(all="ignore"):
            expected = x / den
        y = torch.zeros(len(x), device="mps", dtype=torch.float32)
        op(
            (1,),
            (len(x),),
            (
                cp.asarray(torch.from_numpy(x).to("mps")),
                d if d < 2**31 else d - 2**32,
                cp.asarray(y),
            ),
        )
        compare(y.cpu().numpy(), expected)
        if (j + 1) % 8192 == 0:
            print("f32", j + 1, flush=True)
    return len(divisors) * LANES


def wide_inputs(width, n):
    z = torch.zeros(n)
    x = torch.arange(n, dtype=torch.float32) + 0.25
    yield "primary", 183, ([z, z.clone(), 3, width, n], {1: torch.ones(n)}, (1,), (n,))
    yield "reserve", 98, ([torch.zeros(1), x, z, width, 1, n], {2: x}, (1,), (n,))
    yield (
        "reserve",
        115,
        ([z, x, torch.zeros(1, dtype=torch.int32), 1, width], {0: x}, (1,), (n,)),
    )


def wrong_return(data):
    """Change the MOV immediate before the CALL, leaving the callee intact."""
    code = sass._module(data)[2]
    words = list(struct.iter_unpack("<QQ", code))
    (pc,) = (i for i, (a, _) in enumerate(words) if a & 4095 == 0x944)
    a, b = words[pc - 1]
    assert (
        pc > 0
        and a & 65535 == 0x7802
        and a >> 32 == (pc + 1) * 16
        and b & ((1 << 41) - 1) == 0xF00
    )
    assert data.count(code) == 1
    offset = data.index(code) + (pc - 1) * 16 + 4
    return data[:offset] + struct.pack("<I", pc * 16) + data[offset + 4 :]


def check_returns(root, state, tmp, hashes):
    results = []
    for panel, i, small in wide_inputs(37, 17):
        probes = [
            next(args for p, j, args in wide_inputs(width, 17) if (p, j) == (panel, i))
            for width in WIDTHS
        ]
        layouts = {}
        for suffix in ("cubin", "native.fatbin"):
            rel = Path(panel) / f"{i}.{suffix}"
            data = (root / rel).read_bytes()
            hashes[str(rel)] = digest(data)
            op = prepare(root / rel, "sass", state)
            layouts[suffix] = launch(op, state, panel, i, probes)
            if suffix == "cubin":
                raw = data
        corrupt = tmp / f"bad-{panel}-{i}.cubin"
        corrupt.write_bytes(wrong_return(raw))
        op = prepare(corrupt, "sass", state)
        # The bad return must be unobservable if the call is skipped.
        bypass = launch(op, state, panel, i, [small])
        failures = 0
        for values, _, grid, block in probes:
            buffers = {
                k: v.to("mps")
                for k, v in enumerate(values)
                if isinstance(v, torch.Tensor)
            }
            inputs = tuple(
                cp.asarray(buffers[k]) if k in buffers else v
                for k, v in enumerate(values)
            )
            try:
                op(grid, block, inputs)
            except Unsupported as exc:
                assert "device assertion" in str(exc), str(exc)
                failures += 1
            for k, v in buffers.items():
                assert torch.equal(v.cpu(), values[k])
        assert failures == len(WIDTHS)
        results.append(
            dict(
                panel=panel,
                id=i,
                layouts=layouts,
                bypass=bypass,
                return_faults=failures,
            )
        )
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--root", type=Path, default=Path(".cache/binary"))
    parser.add_argument("--emit", action="store_true")
    parser.add_argument("--dest", type=Path)
    parser.add_argument("--cases", type=int, default=1024, help="divisors per dtype")
    parser.add_argument("--seed", type=int, default=SEED)
    a = parser.parse_args()
    if a.emit:
        a.folder.mkdir(exist_ok=True, parents=True)
        for name, text in sources():
            (a.folder / (name + ".ptx")).write_text(text)
        return
    assert (
        __debug__
        and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
        and torch.backends.mps.is_available()
    )
    assert a.dest and a.cases >= 1
    torch.set_num_threads(1)
    hashes = {}
    report = dict(
        software=runtime_info(torch),
        implicit_fallback=False,
        seed=a.seed,
        cases=a.cases,
        sha256=hashes,
    )
    with (
        tempfile.TemporaryDirectory() as tmp,
        torch.inference_mode(),
        use_compiler(),
        metalport.enable("mps") as state,
    ):
        report["directed_fma"] = directed_fma.check(a.seed, EDGES)
        report["returns"] = check_returns(a.root, state, Path(tmp), hashes)
        ops = {}
        for name, text in sources():
            src = a.folder / (name + ".ptx")
            path = src.with_suffix(".cubin")
            assert src.read_text() == text
            data = path.read_bytes()
            assert sass._module(data)[5]
            hashes[path.name] = digest(data)
            hashes[src.name] = digest(text)
            ops[name] = prepare(path, "sass", state)
        before = state.counts["compiler/llvm_metal"]
        report["comparisons"] = check_integers(ops, a.cases, a.seed)
        report["comparisons"]["f32"] = check_floats(
            ops["div_f32_linear"], a.cases, a.seed
        )
        assert (
            state.counts["compiler/llvm_metal"] - before
            == sum(report["comparisons"].values()) // LANES
        )
    assert report["software"] == runtime_info(torch)
    a.dest.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(report["comparisons"])


if __name__ == "__main__":
    main()
