"""Direct pointers, dynamic shared memory and nullable CuPy arguments."""

from common import setup, step, gpu, check
from metalport.runtime import Unsupported
from pathlib import Path
import torch

here = Path(__file__).resolve().parent
with setup(here / "callers") as state:
    import launch as api

    cp = api.cp
    for r, topic in enumerate(
        (
            "positional tensor launch",
            "shared tile with cached reads",
            "optional RawModule and RawKernel bias",
        ),
        197,
    ):
        with step(state, r, topic, "U04") as rows:
            if r == 199:
                ops = api.variants()
            for w in (16, 64, 128):
                x = torch.randn(5, w)
                a = gpu(x)
                y = torch.zeros_like(a)
                if r == 197:
                    api.positional(
                        (here.parent / "round121/callers/dynamic.cu").read_text(),
                        a,
                        y,
                        w,
                    )
                    errors = [check(y, x.roll(-3, 1) - x, 0, 0)]
                elif r == 198:
                    api.shared(a, y, w)
                    errors = [check(y, x.flip(1), 0, 0)]
                else:
                    args = cp.asarray(a[0]), cp.asarray(a[1]), cp.asarray(y[0])
                    errors = []
                    for op in ops:
                        for bias in (None, args[1], None):
                            op((1,), (w,), (args[0], bias, args[2]))
                            errors.append(
                                check(y[0], x[0] if bias is None else x[0] + x[1], 0, 0)
                            )
                        try:
                            op((1,), (w,), (None, args[1], args[2]))
                        except Unsupported:
                            pass
                        else:
                            raise AssertionError("accepted dereferenced null")
                        check(y[0], x[0], 0, 0)
                rows.append(dict(width=w, errors=errors))
