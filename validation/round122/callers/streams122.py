import cupy as cp
import numpy as np


def pipeline(src, x, first, second):
    reverse=cp.RawKernel(src,'neighbors')
    queue=cp.cuda.get_current_stream()
    arrived=cp.cuda.Event(disable_timing=True)
    a=cp.asarray(x)
    tmp=cp.empty_like(a)
    out=cp.empty_like(a)
    queue.record(arrived)
    first.wait_event(arrived)
    with first:
        assert cp.cuda.get_current_stream() is first
        reverse((a.size//128,),(128,),(a,tmp,np.int32(3)),shared_mem=512)
        ready=first.record()
    assert cp.cuda.get_current_stream() is queue
    second.wait_event(ready)
    reverse((a.size//128,),(128,),(tmp,out,np.int32(7)),shared_mem=512,stream=second)
    done=second.record()
    done.synchronize()
    assert done.done and cp.cuda.get_current_stream() is queue
    return cp.asnumpy(out)
