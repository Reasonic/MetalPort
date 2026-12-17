"""Controlled pybind class tests using the original package import path."""

from pathlib import Path
import torch
import gc
import weakref
from common import setup, step, gpu, check
from metalport.runtime import Unsupported


def rejected(f, *a):
    try:
        f(*a)
    except Unsupported:
        return True
    raise AssertionError("Unsupported operation succeeded")


with setup(Path(__file__).resolve().parent / "stateful") as state:
    from caller import stateful as api

    with step(state, 164, "Scalar constructors and mixed exports", "U03") as rows:
        for n in (13, 1025):
            x = torch.randn(n)
            a = gpu(x)
            ops = [api.Roll(k) for k in (2, 7)]
            rows.append(
                dict(
                    n=n,
                    errors=[
                        check(obj.forward(a), x.roll(-k)) for k, obj in zip((2, 7), ops)
                    ]
                    + [check(api.rotate(a, 4), x.roll(-4))],
                )
            )
        assert rejected(api.Roll, True) and rejected(api.Roll, 2**36)
    with step(state, 165, "Tensor ownership and multiple const methods", "U03") as rows:
        for gain in (1.25, -0.75):
            b = torch.randn(n)
            data = gpu(b)
            handle = weakref.ref(data)
            obj = api.Projection(data, gain)
            del data
            gc.collect()
            assert handle() is not None
            rows.append(
                dict(
                    gain=gain,
                    errors=[
                        check(obj.affine(a), x * gain + b),
                        check(obj.reverse(a), b * gain + x),
                    ],
                )
            )
            del obj
            gc.collect()
            assert handle() is None
    with step(state, 166, "Instance isolation and session expiry", "U03") as rows:
        obj = api.Projection(a, 0.5)
        assert rejected(obj.affine, a[:5]) and rejected(api.Projection, x, 1.0)
        rows.append(dict(error=check(obj.affine(a), x * 1.5)))
assert rejected(obj.affine, a)
with setup(Path(__file__).resolve().parent / "stateful"):
    assert rejected(obj.affine, a)
