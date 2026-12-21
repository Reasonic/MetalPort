"""Plain CuPy client for a module with dynamic scratch space."""
import cupy as cp
import numpy as np


def run(path):
    module = cp.RawModule(path=path)
    module.compile()
    checks = 0
    for name, sign in (("first", 1), ("second", -1)):
        op = module.get_function(name)
        for n in (1, 16, 32, 64):
            x = np.arange(n, dtype=np.int32)
            source = cp.asarray(x)
            dest = cp.asarray(np.full_like(x, -5))
            op((1,), (n,), (source, np.int32(7), dest), shared_mem=n * 4)
            np.testing.assert_array_equal(cp.asnumpy(dest), x + 13 + sign * 7)
            checks += 1
    return checks
