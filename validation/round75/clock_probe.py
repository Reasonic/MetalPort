"""Run only in a disposable process with an external timeout."""
from time import perf_counter
import torch
import os
import math

assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
x=torch.ones(1024,1024,device='mps')
y=x@x
torch.mps.synchronize()
print(torch.__version__,flush=True)
for n in (1,8,16,32,16,8):
    a,b=torch.mps.Event(enable_timing=True),torch.mps.Event(enable_timing=True)
    t=perf_counter()
    a.record()
    for i in range(n):
        y=x@x
    b.record()
    torch.mps.synchronize()
    wall=1000*(perf_counter()-t)
    assert a.query() and b.query()
    print('ready',n,round(wall,4),flush=True)
    elapsed=a.elapsed_time(b)
    print('measured',elapsed,flush=True)
    assert math.isfinite(elapsed) and 0<elapsed<=wall*1.1 and y[0,0].item()==1024
    del a,b

# Repeated elapsed_time and back-to-back records are common in profiling loops.
for n in (0,1):
    a,b=torch.mps.Event(enable_timing=True),torch.mps.Event(enable_timing=True)
    a.record()
    if n:
        y=x@x
    b.record()
    torch.mps.synchronize()
    assert a.query() and b.query()
    print('repeat',n,flush=True)
    for _ in range(2):
        print('interval',a.elapsed_time(b),flush=True)
    del a,b
