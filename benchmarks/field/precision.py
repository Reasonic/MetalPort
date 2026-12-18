"""Finite FP64 mathematical differential checks using CPU bit patterns."""

import argparse
import json
import os
import time
from pathlib import Path

import numpy as np
import torch

from metalport.benchmark import runtime_info
from metalport.compiler import cuda
from metalport.runtime import Unsupported

N = 65536
OPS = ("sqrt", "exp", "log", "log1p", "tanh", "fabs", "pow")


def fixtures(rng):
    normal = rng.integers(1 << 52, 0x7FF0000000000000, N, dtype="i8").view("f8")
    normal[:6] = [1.0, 0.5, 2.0, 1e-300, 1e300, 4.0]
    yield "sqrt", normal, None, np.sqrt(normal)
    x = rng.uniform(-708.0, 709.0, N)
    x[:6] = [1e-200, 0.0, -1e-200, 1.0, -1.0, np.log(2.0)]
    yield "exp", x, None, np.exp(x)
    yield "log", normal, None, np.log(normal)
    z = rng.uniform(-0.999999, 2, N)
    z[:6] = [1e-300, 0.0, -1e-300, 1e300, np.nextafter(-1.0, 0.0), -0.1]
    yield "log1p", z, None, np.log1p(z)
    w = rng.uniform(-21.0, 21.0, N)
    w[:7] = [1e-300, 0.0, -1e-300, 1e300, 0.25, 0.125, -0.125]
    yield "tanh", w, None, np.tanh(w)
    yield "fabs", x, None, np.abs(x)
    base = rng.uniform(0.01, 12.0, N)
    power = rng.uniform(-10.0, 10.0, N)
    base[:6] = [0.0, 0.0, -3.0, -2.0, -4.0, -3.0]
    power[:6] = [0.5, 0.0, -2.0, 3.0, 2.0, 4.0]
    yield "pow", base, power, np.power(base, power)


def kernels():
    for fn in OPS:
        signature = "double *x,double *e" if fn == "pow" else "double *x"
        args = "x[i],e[i]" if fn == "pow" else "x[i]"
        yield (
            fn,
            cuda(
                'extern "C" __global__ void k('
                + signature
                + "){int i=blockDim.x*blockIdx.x+threadIdx.x;x[i]="
                + fn
                + "("
                + args
                + ");}",
                "k",
            ),
        )


def device(x):
    return torch.from_numpy(x.view("i8")).to("mps")


@torch.inference_mode()
def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    p.add_argument("--seed", type=int, default=3250)
    p.add_argument("--count", type=int, default=1)
    p.add_argument("--seconds", type=float)
    a = p.parse_args()
    assert (
        __debug__
        and os.environ.get("PYTORCH_ENABLE_MPS_FALLBACK") == "0"
        and torch.backends.mps.is_available()
    )
    start = time.monotonic()
    info = runtime_info(torch)
    k = dict(kernels())
    rng = np.random.default_rng(a.seed)
    worst = {fn: 0.0 for fn in OPS}
    for j in range(a.count):
        for fn, x, y, ref in fixtures(rng):
            buf = device(x)
            k[fn].launch((N // 256,), (256,), (buf,) if y is None else (buf, device(y)))
            v = buf.cpu().numpy().view("f8")
            assert np.isfinite(v).all() and np.array_equal(v == 0, ref == 0)
            err = np.max(np.abs(v - ref) / np.maximum(np.abs(ref), np.finfo("f8").tiny))
            if not j:
                print(fn, err, flush=True)
            worst[fn] = max(worst[fn], float(err))
            if fn in ("sqrt", "fabs"):
                assert np.array_equal(v.view("i8"), ref.view("i8"))
            assert err < (2.0e-14 if fn == "pow" else 2.0e-15), (j, fn, err)
        if j % 100 == 0:
            print(j + 1, round(time.monotonic() - start, 2), worst, flush=True)
        if a.seconds and time.monotonic() - start >= a.seconds:
            break
    rejected = 0
    for fn, value in [
        ("log", 0.0),
        ("log", -1.0),
        ("exp", 1000.0),
        ("sqrt", -1.0),
        ("log1p", -1.0),
        ("tanh", np.inf),
    ]:
        x = np.ones(256)
        x[17] = value
        buf = device(x)
        try:
            k[fn].launch((1,), (256,), (buf,))
        except Unsupported:
            assert torch.equal(buf.cpu(), torch.from_numpy(x.view("i8")))
            rejected += 1
        else:
            raise AssertionError(fn)
    assert info == runtime_info(torch)
    data = dict(
        software=info,
        seed=a.seed,
        batches=j + 1,
        values_per_op=N * (j + 1),
        elapsed=time.monotonic() - start,
        worst_relative=worst,
        rejected=rejected,
        implicit_fallback=False,
    )
    a.out.write_text(json.dumps(data, indent=2, allow_nan=False) + "\n")
    print(j + 1, rejected, worst)


if __name__ == "__main__":
    main()
