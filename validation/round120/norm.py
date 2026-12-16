"""Numerical guardrails for mixed storage, FP32 accumulation and final casts."""
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import numpy as np
import torch
import metalport
from metalport.compat import prepare

ROOT=Path(__file__).resolve().parents[2]
HERE=Path(__file__).parent/'callers'
OUT=ROOT/'outputs/round120'


@torch.inference_mode()
def main(mode,device):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    review=prepare(HERE/'norm120.py')['review_count']
    if mode=='before':
        assert review
        return dict(review=review)
    assert not review
    sys.path.insert(0,str(HERE))
    ref=json.loads((OUT/'triton.json').read_bytes())
    assert hashlib.sha256((HERE/'norm120.py').read_bytes()).hexdigest()==ref['source']
    def sync():
        if device=='mps':
            torch.mps.synchronize()
    cases=[]
    with metalport.enable(device,root=HERE,placement=mode) as ctx:
        import norm120
        for r,n in [tuple(t['shape']) for t in ref['rows']]+[(32,7168),(3,65539)]:
            p=n+5
            ix=np.arange(r*p,dtype=np.int32).reshape(r,p)
            a=torch.from_numpy(((ix%31)-14).astype(np.float32)/8)
            b=torch.from_numpy(((ix%13)-6).astype(np.float32)/4)
            z=(a.double()+b.double())[:,:n]
            target=z*(z.square().mean(1,keepdim=True)+1e-5).rsqrt()
            f,h,bf=torch.float32,torch.float16,torch.bfloat16
            for u,v,w in ((h,h,h),(bf,bf,bf),(bf,h,f),(h,f,bf),(f,f,f)):
                x,y=a.to(device,u)[:,:n],b.to(device,v)[:,:n]
                out=torch.full((r,p),-99.,device=device,dtype=w)
                kernel=norm120.rms_residual[(r,)]
                ms=[]
                for _ in range(6):
                    sync()
                    t=perf_counter()
                    kernel(x,p,y,p,out[:,:n],p,n,128)
                    sync()
                    ms.append(1000*(perf_counter()-t))
                assert (out[:,n:]==-99.).all() and out.device.type==device
                actual=out.cpu()[:,:n].double()
                err=float((actual-target).norm()/target.norm())
                assert err<{f:1e-6,h:.0005,bf:.004}[w],err
                interp=None
                if (u,v,w)==(h,h,h) and n<=4099:
                    control=next(t for t in ref['rows'] if t['shape']==[r,n])
                    raw=(ROOT/f'.cache/round120/ref-{n}.bin').read_bytes()
                    assert hashlib.sha256(raw).hexdigest()==control['digest']
                    assert hashlib.sha256(a.half().numpy().tobytes()+b.half().numpy().tobytes()).hexdigest()==control['inputs']
                    expected=torch.frombuffer(bytearray(raw),dtype=h).reshape(r,p)[:,:n].double()
                    interp=float((expected-actual).norm()/expected.norm())
                    assert interp<.0005
                cases.append(dict(shape=[r,n],types=list(map(str,(u,v,w))),error=err,interpreter=interp,
                                  times=ms,median=median(ms[1:]),padding=True))
        print(mode,device,len(cases),dict(ctx.counts),max(c['interpreter'] or 0 for c in cases))
        return dict(mode=mode,device=device,fallback='0',rows=cases,calls=dict(ctx.counts))


if __name__=='__main__':
    mode,device=sys.argv[1:]
    torch.set_num_threads(4)
    (OUT/f'norm-{mode}-{device}.json').write_text(json.dumps(main(mode,device),indent=2,allow_nan=False)+'\n')
