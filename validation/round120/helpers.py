"""Compare two CuPy interfaces and a C++ extension to FP64 arithmetic."""
import ast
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
from metalport.cuda_binding import resolve
from metalport.cuda_subset import lower
from metalport.runtime import Unsupported

HERE=Path(__file__).parent/'callers'
OUT=HERE.parents[2]/'outputs/round120'


def inputs():
    return {s.targets[0].id:s.value.value for s in ast.parse((HERE/'affine120.py').read_text()).body
            if isinstance(s,ast.Assign)}


@torch.inference_mode()
def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    src=inputs()
    if mode=='before':
        assert lower(src['KERNEL'],'normalized') is None
        try:
            resolve(src['CPP'],src['KERNEL']+src['WRAPPER'],['project'],{})
        except Unsupported:
            return dict(rejected=True)
        raise AssertionError('baseline should reject')
    assert lower(src['KERNEL'],'normalized') and any(x['kind']=='adapter' for x in prepare(HERE/'affine120.py')['findings'])
    sys.path.insert(0,str(HERE))
    rows=[]
    with metalport.enable('mps',root=HERE,placement=mode) as ctx:
        import affine120 as api
        fn=api.build()
        raw,module=api.raw(),api.module()
        for f in (raw,module):
            f.compile()
        gen=torch.Generator().manual_seed(120)
        for n in (1,255,257,4099,1048583):
            a,b=torch.randn(2,n,device='cpu',generator=gen)
            a*=4.
            ref=(a.double()*(b.double().square()+.25).rsqrt()).clamp(-4.,4.)*1.75+.125
            def place(t):
                buf=torch.full((n+10,),-72.,device='mps')
                return buf[5:-5].copy_(t)
            x,y=place(a),place(b)
            buf=torch.full((n+9,),-99.,device='mps')
            z=buf[3:-6]
            args=(api.cp.ndarray(x),api.cp.ndarray(y),np.float32(1.75),api.cp.ndarray(z),np.int32(n))
            def launch(f):
                f(((n+255)//256,),(256,),args)
                return z
            calls=(lambda:fn(x,y,1.75),lambda:launch(raw),lambda:launch(module),
                   lambda:(x*(y*y+.25).rsqrt()).clamp(-4.,4.)*1.75+.125)
            times=[[] for _ in calls]
            worst=[0.]*4
            for j in range(8):
                for t in range(4):
                    i=(j+t)%4
                    if i in (1,2):
                        z.fill_(float('nan'))
                    torch.mps.synchronize()
                    start=perf_counter()
                    out=calls[i]()
                    torch.mps.synchronize()
                    times[i].append((perf_counter()-start)*1000)
                    assert out.is_mps
                    actual=out.cpu()
                    e=float((actual.double()-ref).norm()/ref.norm())
                    assert e<2e-6,e
                    worst[i]=max(worst[i],e)
                    if i==0 and not j:
                        first=actual
                    if i<3:
                        assert torch.equal(first,actual)
            assert (buf[:3]==-99).all() and (buf[-6:]==-99).all()
            rows.append(dict(n=n,times=times,median=[median(t[1:]) for t in times],worst=worst,exact=True))
        print(mode,rows[-1]['median'],dict(ctx.counts))
        return dict(mode=mode,rows=rows,fallback='0',calls=dict(ctx.counts))


if __name__=='__main__':
    mode=sys.argv[1]
    (OUT/f'helpers-{mode}.json').write_text(json.dumps(run(mode),indent=2,allow_nan=False)+'\n')
