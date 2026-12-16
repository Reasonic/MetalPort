import cupy as cp
import numpy as np


def invoke(code, x, ids):
    source = cp.asarray(x)
    index = cp.asarray(ids)
    out = cp.zeros_like(source)
    stream = cp.cuda.get_current_stream()
    pick = cp.RawKernel(code, "lookup")
    pick.compile()
    pick((1,), (32,), (source, index, out, np.int32(ids.size)), stream=stream)
    module = cp.RawModule(code=code)
    scan = module.get_function("prefix")
    result = cp.empty_like(out)
    scan((out.size // 64,), (64,), (out, result))
    return cp.asnumpy(out), cp.asnumpy(result)
