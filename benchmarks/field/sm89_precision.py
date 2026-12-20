"""Isolate the effect of compensated EX2 on the SM89 timestep image and a random sample."""

import argparse
from copy import copy
from dataclasses import replace
import json
import os
from pathlib import Path

import numpy as np
import torch

import metalport
from metalport import cupy_ops as cp
from metalport.benchmark import runtime_info
from metalport.compiler import ptx, use_compiler
from metalport.compiler.exponential import SOURCE
from benchmarks.compatibility.fetch import digest
from .binary import FORMATS, prepare
from .sm89_boundaries import embed

WIDTHS = (64, 128, 256, 320, 512, 768, 1024, 2048, 4096)
SEED = 9821469
STEPS = 1000
SIZE = 2**23

UNARY = """.version 8.5
.target sm_89
.address_size 64
.visible .entry exp2_control(.param .u64 src,.param .u64 dst)
{
.reg .b32 %r<3>;
.reg .b64 %d<7>;
.reg .f32 %f<2>;
mov.u32 %r0, %tid.x;
mov.u32 %r1, %ctaid.x;
mad.lo.u32 %r2, %r1, 256, %r0;
mul.wide.u32 %d0, %r2, 4;
ld.param.u64 %d1, [src];
ld.param.u64 %d2, [dst];
cvta.to.global.u64 %d3, %d1;
cvta.to.global.u64 %d4, %d2;
add.s64 %d5, %d4, %d0;
add.s64 %d6, %d3, %d0;
ld.global.f32 %f0, [%d6];
ex2.approx.ftz.f32 %f1, %f0;
st.global.f32 [%d5], %f1;
ret;
}
"""


def control(plan):
    """Vary one generated Metal operation, preserving all FTZ and bounds checks."""
    code = plan.source
    assert code.count(SOURCE) == 1
    body = code.replace(SOURCE, "")
    assert body.count("mp_ex2_ftz(") == 1
    return replace(plan, source=body.replace("mp_ex2_ftz(", "precise::exp2("))


def sample():
    rng = np.random.default_rng(SEED)
    x = np.concatenate(
        [rng.uniform(-126, 128, SIZE // 2), rng.uniform(-1, 1, SIZE // 2)]
    ).astype(np.float32)
    # A sampled float can round up to 128 and overflow to positive infinity.
    with np.errstate(over="ignore"):
        ref = np.exp2(x.astype(np.float64)).astype(np.float32)
    ref[ref < np.finfo(np.float32).tiny] = 0.0
    src = torch.from_numpy(x).to("mps")
    op = ptx.compile_module(UNARY)[1]
    results = {}
    for name, plan in (("control", control(op)), ("compensated", op)):
        out = torch.empty_like(src)
        plan.launch((SIZE // 256,), (256,), [src, out])
        actual = out.cpu().numpy()
        assert np.all(actual >= 0) and np.array_equal(
            np.isposinf(actual), np.isposinf(ref)
        )
        distance = np.abs(actual.view(np.int32).astype(np.int64) - ref.view(np.int32))
        assert distance.max() <= 1
        results[name] = int(np.count_nonzero(distance))
    assert np.array_equal(src.cpu().numpy(), x)
    return results


def compare(y, ref):
    assert torch.isfinite(y).all()
    outside = ~torch.isclose(y, ref, atol=3e-5, rtol=3e-5)
    return dict(max_abs=float((y - ref).abs().max()), outside=int(outside.sum()))


def measure(op, state):
    old = copy(op)
    old.compiled = control(op.compiled)
    rows = []
    times = torch.arange(STEPS, dtype=torch.float32)
    for w in WIDTHS:
        a, ref, g, b = embed(times, w)
        reduced = embed(times, w, reduced=True)[1][1]
        row = dict(width=w)
        for name, k in (("control", old), ("compensated", op)):
            before = state.counts["compiler/llvm_metal"]
            x, y = a[0].to("mps"), a[1].to("mps")
            k(g, b, (cp.asarray(x), cp.asarray(y), *a[2:]))
            assert state.counts["compiler/llvm_metal"] == before + 1
            assert torch.equal(x.cpu(), a[0])
            out = y.cpu()
            row[name] = dict(
                pytorch=compare(out, ref[1]), reduced=compare(out, reduced)
            )
        rows.append(row)
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dest", type=Path)
    parser.add_argument("--root", type=Path, default=Path(".cache/binary"))
    args = parser.parse_args()
    assert __debug__ and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
    assert torch.backends.mps.is_available()
    software = runtime_info(torch)
    torch.set_num_threads(1)
    layouts = {}
    with torch.inference_mode(), use_compiler(), metalport.enable("mps") as state:
        sample_errors = sample()
        print("EX2 differences", sample_errors, flush=True)
        for suffix in FORMATS:
            path = args.root / "primary" / f"55.{suffix}"
            op = prepare(path, "sass" if suffix in FORMATS[3:] else "fatbin_ptx", state)
            rows = measure(op, state)
            layouts[suffix] = dict(sha256=digest(path.read_bytes()), rows=rows)
            print(
                suffix,
                sum(WIDTHS) * STEPS,
                [
                    sum(r[k]["pytorch"]["outside"] for r in rows)
                    for k in ("control", "compensated")
                ],
                flush=True,
            )
    assert runtime_info(torch) == software
    report = dict(
        software=software,
        implicit_fallback=False,
        seed=SEED,
        size=SIZE,
        steps=STEPS,
        ex2=sample_errors,
        layouts=layouts,
    )
    args.dest.write_text(json.dumps(report, allow_nan=False, indent=2) + "\n")


if __name__ == "__main__":
    main()
