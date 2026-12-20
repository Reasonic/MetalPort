"""Bit-level directed FMA differential test with an integer-only oracle."""

from pathlib import Path
import random
from tempfile import TemporaryDirectory

import numpy as np
import torch
from metalport import cupy_ops as cp

INF = 0x7F800000
SIGN = 0x80000000
MODES = ("rz", "rm", "rp")


def units(x):
    """Signed integer count of the smallest FP32 subnormal."""
    exponent = (x >> 23) & 255
    significand = x & 0x7FFFFF
    if exponent:
        significand = (significand | 0x800000) << (exponent - 1)
    return -significand if x & SIGN else significand


def expected(a, b, c):
    """Compute the fused result in units of 2**-298 before rounding."""
    ps, cs = (a ^ b) & SIGN, c & SIGN
    x, y, z = a & ~SIGN, b & ~SIGN, c & ~SIGN
    if max(x, y, z) > INF or (
        INF in (x, y) and (not x or not y or (z == INF and ps != cs))
    ):
        return (0x7FC00000,) * 3
    if INF in (x, y):
        return (ps | INF,) * 3
    if z == INF:
        return (c,) * 3
    exact = units(a) * units(b) + (units(c) << 149)
    if not exact:
        return (ps,) * 3 if ps == cs else (0, SIGN, 0)
    magnitude = abs(exact)
    shift = max(149, magnitude.bit_length() - 24)
    q, remainder = divmod(magnitude, 1 << shift)
    floor = ((shift - 149) << 23) + q
    lower = min(INF - 1, floor)
    upper = min(INF, floor + bool(remainder))
    if exact < 0:
        return SIGN | lower, SIGN | upper, SIGN | lower
    return lower, lower, upper


def program():
    params = ", ".join(f".param .u64 a{i}" for i in range(6))
    lines = [
        ".version 8.5",
        ".target sm_89",
        ".address_size 64",
        f".visible .entry directed({params})",
        "{",
        ".reg .b64 %d<19>;",
        ".reg .b32 %r<4>;",
        ".reg .f32 %f<6>;",
        "mov.u32 %r0, %tid.x;",
        "mov.u32 %r1, %ctaid.x;",
        "mad.lo.u32 %r2, %r1, 256, %r0;",
        "mul.wide.u32 %d18, %r2, 4;",
    ]
    for i in range(6):
        lines.extend(
            [
                f"ld.param.u64 %d{i}, [a{i}];",
                f"cvta.to.global.u64 %d{i + 6}, %d{i};",
                f"add.s64 %d{i + 12}, %d{i + 6}, %d18;",
            ]
        )
        if i < 3:
            lines.append(f"ld.global.f32 %f{i}, [%d{i + 12}];")
        else:
            lines.extend(
                [
                    f"fma.{MODES[i - 3]}.f32 %f{i}, %f0, %f1, %f2;",
                    f"st.global.f32 [%d{i + 12}], %f{i};",
                ]
            )
    return "\n".join(lines + ["ret;", "}", ""])


def check(seed, edges, blocks=512):
    assert __debug__
    rng = random.Random(seed)
    triples = [(a, b, c) for a in edges for b in edges for c in edges]
    assert len(triples) <= blocks * 256
    while len(triples) < blocks * 256:
        a, b, c = (rng.getrandbits(32) for _ in range(3))
        triples.append((a, b, c) if len(triples) % 8 else (a, 0x3F800000, a ^ SIGN))
    refs = np.array([expected(*row) for row in triples], dtype=np.uint32)
    inputs = np.array(triples, dtype=np.uint32).T.copy().view(np.float32)
    buffers = [torch.from_numpy(v).to("mps") for v in inputs]
    buffers.extend(torch.zeros_like(buffers[0]) for _ in MODES)
    with TemporaryDirectory() as tmp:
        path = Path(tmp) / "directed.ptx"
        path.write_text(program())
        op = cp.RawModule(path=str(path)).get_function("directed")
        op((blocks,), (256,), tuple(cp.asarray(x) for x in buffers))
    for i, mode in enumerate(MODES):
        got = buffers[i + 3].cpu().numpy().view(np.uint32)
        ref = refs[:, i]
        both_nan = ((got & 0x7FFFFFFF) > INF) & ((ref & 0x7FFFFFFF) > INF)
        diff = np.nonzero((got != ref) & ~both_nan)[0]
        if len(diff):
            j = diff[0]
            raise AssertionError(
                (mode, len(diff), tuple(map(hex, triples[j])), hex(got[j]), hex(ref[j]))
            )
    return len(MODES) * len(triples)
