"""Run a CUDA caller unchanged under two placements and two pinned adapters."""
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).resolve().parent/'callers'
OUT=ROOT/'outputs/round117'
sys.path.insert(0,str(HERE))


def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    if mode in ('mpsify','TorchDevice'):
        from validation.round41.segment import competitor
        if mode=='mpsify':
            competitor(mode)
        scope=nullcontext()
    else:
        import metalport
        scope=metalport.enable('mps',placement=mode,root=HERE)
    import torch
    sync=torch.mps.synchronize
    gen=torch.Generator().manual_seed(2117)
    inputs=[]
    host=torch.Tensor.cpu
    for dtype in (torch.bfloat16,torch.float16):
        for h,g,n,d in [(14,2,1025,64),(8,2,2048,128),(16,4,4096,128)]:
            q=torch.randn(1,h,1,d,device='cpu',generator=gen).to(dtype)
            k,v=torch.randn(2,1,g,n,d,device='cpu',generator=gen).to(dtype)
            digest=hashlib.sha256(b''.join(x.view(torch.uint8).numpy().tobytes() for x in (q,k,v))).hexdigest()
            a,b=[t.double().repeat_interleave(h//g,1) for t in (k,v)]
            gold=((q.double()@a.transpose(-1,-2))*d**-.5).softmax(-1)@b
            inputs.append((dtype,h,g,n,d,q,k,v,gold,digest))
    if mode=='TorchDevice':
        competitor(mode)
    rows=[]
    with torch.inference_mode(),scope as ctx:
        sync()
        start=perf_counter()
        import decode117
        sync()
        setup=perf_counter()-start
        for dtype,h,g,n,d,q,k,v,gold,digest in inputs:
            data=decode117.place(q,k,v)
            assert all(x.is_mps and x.dtype==dtype for x in data)
            times=[]
            errors=[]
            for i in range(10):
                sync()
                start=perf_counter()
                y=decode117.decode(*data)
                sync()
                times.append(1000*(perf_counter()-start))
                assert y.is_mps and y.dtype==dtype and y.shape==q.shape
                t=host(y).double()
                errors.append(float((t-gold).norm()/gold.norm()) if t.isfinite().all() else None)
            passed=all(x is not None and x<.012 for x in errors)
            rows.append(dict(dtype=str(dtype),n=n,d=d,h=h,g=g,digest=digest,errors=errors,
                             passed=passed,first=times[0],warm=times[1:],median=median(times[1:])))
        print(mode,[(r['n'],r['passed'],round(r['median'],3)) for r in rows],dict(ctx.counts) if ctx else {})
        return dict(mode=mode,device='mps',fallback='0',setup=setup,rows=rows,calls=dict(ctx.counts) if ctx else {})


if __name__=='__main__':
    mode=sys.argv[1]
    (OUT/f'compare-{mode}.json').write_text(json.dumps(run(mode),indent=2,allow_nan=False)+'\n')
