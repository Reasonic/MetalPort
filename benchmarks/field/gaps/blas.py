"""Run the same upstream FP32 GEMM helper through Accelerate and MetalPort."""

import ctypes as C
import itertools
import subprocess
import sys
import tempfile
from pathlib import Path

import torch

from metalport.compiler.extension import resolve
from metalport.runtime import session

from . import HERE, save, source


def program(side, ext):
    s = source(f"math_functions_{side}.{ext}")
    start = s.index(f"template <>\nvoid {side}_gemm<float>")
    body = s[start : s.index("\n}", start) + 2]
    return (HERE / f"minkowski.{ext}").read_text().replace("// UPSTREAM", body)


@torch.inference_mode()
def main(path):
    torch.manual_seed(35)
    fn = resolve(
        "", program("gpu", "cu"), ["project"], dict(extra_ldflags=["-lcublas"])
    ).project
    rows = []
    with tempfile.TemporaryDirectory() as tmp, session("mps") as counts:
        code = Path(tmp) / "native.cpp"
        code.write_text(program("cpu", "cpp"))
        lib = Path(tmp) / "reference.dylib"
        subprocess.run(
            [
                "xcrun",
                "clang++",
                "-dynamiclib",
                "-DACCELERATE_NEW_LAPACK",
                "-std=c++17",
                "-framework",
                "Accelerate",
                str(code),
                "-o",
                str(lib),
            ],
            check=True,
        )
        reference = C.CDLL(str(lib)).reference
        ptr = C.c_void_p
        reference.argtypes = [C.c_int] * 5 + [C.c_float, ptr, ptr, C.c_float, ptr]
        reference.restype = None
        for (m, n, k), ta, tb, beta in itertools.product(
            [(1, 7, 5), (17, 13, 9), (31, 33, 64), (67, 35, 19)],
            (False, True),
            (False, True),
            (0.0, -0.375, 1.0),
        ):
            values = [torch.randn(size) for size in (m * k, k * n, m * n)]
            a, b, c = values
            expected = c.clone()
            alpha = 0.625
            reference(
                ta,
                tb,
                m,
                n,
                k,
                alpha,
                a.data_ptr(),
                b.data_ptr(),
                beta,
                expected.data_ptr(),
            )
            dev = [v.to("mps") for v in values]
            got = fn(*dev, m, n, k, alpha, beta, ta, tb)
            assert got.is_mps and all(
                torch.equal(t.cpu(), v) for t, v in zip(dev, values)
            )
            cpu = got.cpu()
            torch.testing.assert_close(cpu, expected, atol=1e-5, rtol=1e-5)
            rows.append(
                dict(
                    dims=[m, n, k],
                    ta=ta,
                    tb=tb,
                    beta=beta,
                    max_abs=float((cpu - expected).abs().max()),
                )
            )
        assert counts["compiler/sgemm_mps"] == len(rows)
    save(path, rows=rows, calls=dict(counts))


if __name__ == "__main__":
    main(sys.argv[1])
