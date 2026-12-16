"""Repeat long-cache GQA on identical inputs while varying allocation order."""
from contextlib import nullcontext
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa
import metalport

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round117'


def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    if mode=='before':
        assert Path(metalport.__file__).resolve().parent==ROOT/'.cache/round117/before/metalport'
    gen=torch.Generator().manual_seed(117)
    rows=[]
    sync=torch.mps.synchronize
    actual='dynamic' if mode=='before' else mode
    with torch.inference_mode(),metalport.enable('mps',placement=actual,root=Path(__file__).parent,external_sdpa=True) as ctx:
        for dtype in (torch.bfloat16,torch.float16):
            for b,h,g,n,d in [(1,14,2,1025,64),(1,14,2,1032,64),(1,16,4,1024,128),
                              (2,8,1,1279,80),(1,6,3,2047,96),(1,8,2,4096,128)]:
                def rand(*shape):
                    return torch.randn(*shape,device='cpu',generator=gen).to(dtype)
                q=rand(b,h,1,d)
                k,v=rand(2,b,g,n,d)
                a,c=[t.double().repeat_interleave(h//g,1) for t in (k,v)]
                ref=((q.double()@a.transpose(-1,-2))*.125).softmax(-1)@c
                valid=torch.ones((1,1,1,n),device='mps',dtype=torch.bool)
                stats=[[],[],[]]
                for i in range(13):
                    # Vary both storage offsets and the preceding allocations.
                    # All logical inputs and unused sentinel regions are initialized.
                    pads=(0,1,31,128)
                    extra=pads[i%len(pads)]
                    sentinel=(float('nan'),0.,32768.)[i%3]
                    def load(x):
                        buf=torch.full((x.numel()+extra+256,),sentinel,device='mps',dtype=dtype)
                        return buf[extra:extra+x.numel()].view_as(x).copy_(x)
                    junk=[torch.full((h,n+(i%5)),sentinel,dtype=dtype,device='mps') for _ in range(i%4)]
                    x,y,z=map(load,(q,k,v))
                    del junk
                    for j in [(i+p)%3 for p in range(3)]:
                        with torch._C.DisableTorchFunction() if j!=2 else nullcontext():
                            sync()
                            t=perf_counter()
                            result=sdpa(x,y,z,valid if j==1 else None,scale=.125,enable_gqa=True)
                            sync()
                            ms=1000*(perf_counter()-t)
                        assert result.is_mps and result.dtype==dtype and result.shape==x.shape
                        out=result.cpu().double()
                        finite=bool(out.isfinite().all())
                        err=float((out-ref).norm()/ref.norm()) if finite else None
                        stats[j].append(dict(ms=ms,l2=err))
                counts=[sum(s['l2'] is None or s['l2']>.012 for s in arr) for arr in stats]
                times=[median(s['ms'] for s in arr[1:]) for arr in stats]
                print(mode,dtype,n,d,counts,[round(t,3) for t in times],flush=True)
                rows.append(dict(dtype=str(dtype),b=b,h=h,g=g,n=n,d=d,stats=stats,failures=counts,median=times))
        return dict(mode=mode,device='mps',fallback='0',calls=dict(ctx.counts),rows=rows)


if __name__=='__main__':
    mode=sys.argv[1]
    (OUT/f'probe-{mode}.json').write_text(json.dumps(run(mode),indent=2,allow_nan=False)+'\n')
