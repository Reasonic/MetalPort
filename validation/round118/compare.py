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
OUT=ROOT/'outputs/round118'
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
        scope=metalport.enable('mps',placement="source" if mode=="before" else mode,root=HERE)
    import torch
    sync=torch.mps.synchronize
    gen=torch.Generator().manual_seed(2118)
    inputs=[]
    host=torch.Tensor.cpu
    for dtype in (torch.bfloat16,torch.float16):
        for b,h,g,m,n,d,layout in [(1,14,2,3,1027,64,'shared'),(2,8,2,8,2049,128,'batch'),
                                  (2,6,3,4,1024,65,'per_head'),(1,16,4,8,4096,128,'none')]:
            q=torch.randn(b,m,h,d,device='cpu',generator=gen).to(dtype)
            k,v=torch.randn(2,b,g,n,d,device='cpu',generator=gen).to(dtype)
            mask=None
            if layout!='none':
                shape={'shared':(m,n),'batch':(b,1,m,n),'per_head':(b,h,m,n)}[layout]
                mask=torch.rand(shape,generator=gen,device='cpu')>.3
                mask[...,1,:]=False
                mask[...,-1,:]=False
                mask[...,-1,-2:]=True
            if layout!='shared':
                k,v=[t.transpose(1,2).contiguous().transpose(1,2) for t in (k,v)]
            tensors=[q,k,v]+([] if mask is None else [mask])
            digest=hashlib.sha256(b''.join(t.contiguous().view(torch.uint8).numpy().tobytes() for t in tensors)).hexdigest()
            a,c=[t.double().repeat_interleave(h//g,1) for t in (k,v)]
            gold=torch.nn.functional.scaled_dot_product_attention(q.transpose(1,2).double(),a,c,mask)
            inputs.append((dtype,h,g,n,d,q,k,v,mask,gold,digest,layout))
    if mode=='TorchDevice':
        competitor(mode)
    rows=[]
    with torch.inference_mode(),scope as ctx:
        sync()
        start=perf_counter()
        import decode118
        sync()
        setup=perf_counter()-start
        for dtype,h,g,n,d,q,k,v,mask,gold,digest,layout in inputs:
            data=decode118.place(q,k,v,mask)
            assert all(x.is_mps and x.dtype==dtype for x in data[:3])
            times=[]
            errors=[]
            for i in range(10):
                sync()
                start=perf_counter()
                y=decode118.decode(*data)
                sync()
                times.append(1000*(perf_counter()-start))
                assert y.is_mps and y.dtype==dtype and y.shape==gold.shape
                t=host(y).double()
                errors.append(float((t-gold).norm()/gold.norm()) if t.isfinite().all() else None)
            passed=all(x is not None and x<.012 for x in errors)
            rows.append(dict(dtype=str(dtype),n=n,d=d,h=h,g=g,layout=layout,shape=list(gold.shape),digest=digest,errors=errors,
                             passed=passed,first=times[0],warm=times[1:],median=median(times[1:])))
        print(mode,[(r['n'],r['passed'],round(r['median'],3)) for r in rows],dict(ctx.counts) if ctx else {})
        return dict(mode=mode,device='mps',fallback='0',setup=setup,rows=rows,calls=dict(ctx.counts) if ctx else {})


if __name__=='__main__':
    mode=sys.argv[1]
    (OUT/f'compare-{mode}.json').write_text(json.dumps(run(mode),indent=2,allow_nan=False)+'\n')
