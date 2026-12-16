"""One formula through three independently parsed callers, including pitched rows."""
import ast
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import torch
import metalport
from metalport.compat import prepare
from metalport.cuda_binding import resolve
from metalport.cuda_subset import lower
from metalport.runtime import Unsupported

HERE = Path(__file__).resolve().parent/'callers'
OUT = HERE.parents[2]/'outputs/round118'


def sources():
    body = ast.parse((HERE/'grid118.py').read_text()).body
    return {s.targets[0].id: (ast.literal_eval(s.value) if isinstance(s.value,ast.Constant)
                             else ast.literal_eval(s.value.right)) for s in body if isinstance(s,ast.Assign)}


@torch.inference_mode()
def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    src=sources()
    grid=lower(src['KERNEL'],'blend')
    tiled=prepare(HERE/'tiles118.py')['review_count']==0
    if mode=='before':
        assert not grid and not tiled
        try:
            resolve(src['CPP'],src['KERNEL']+src['CUDA'],['distance'],{})
        except Unsupported:
            return dict(mode=mode,rejected=['while','fixed_grid','tiled'])
        raise AssertionError('unexpected old binding')
    assert grid.grid_stride and tiled
    sync=torch.mps.synchronize
    rows=[]
    interpreter=[]
    rng=torch.Generator().manual_seed(118)
    with metalport.enable('mps',placement=mode,root=HERE) as ctx:
        import grid118 as lib
        import tiles118
        fn=lib.build().distance
        raw=lib.raw()
        for r,w in [(1,13),(3,128),(5,257),(127,4099)]:
            x,y=torch.randn((2,r,w+5),device='cpu',generator=rng)
            a,b=[t[:,2:-3].contiguous().to('mps') for t in (x,y)]
            gold=(x.double()[:,2:-3]-y.double()[:,2:-3]).square()+x.double()[:,2:-3]*.5
            u,v=[t.to('mps')[:,2:-3] for t in (x,y)]
            pad=torch.full((r,w+7),-19.,device='mps')
            target=pad[:,3:-4]
            buf=torch.full((r*w+6,),-99.,device='mps')
            out=buf[3:-3].view(r,w)
            args=[lib.cp.ndarray(z) for z in (a,b,out)]
            def cupy():
                lib.apply(raw,*args)
                return out
            def triton():
                tiles118.tiled[(r,)](u,w+5,v,w+5,target,w+7,w,128)
                return target
            paths=[lambda:fn(a,b),cupy,triton,lambda:(a-b).square()+a*.5]
            times=[[] for _ in paths]
            worst=[0.]*4
            for step in range(10):
                for i in range(4):
                    idx=(step+i)%4
                    sync()
                    t=perf_counter()
                    result=paths[idx]()
                    sync()
                    times[idx].append(1000*(perf_counter()-t))
                    assert result.is_mps and result.shape==gold.shape
                    err=float((result.cpu().double()-gold).norm()/gold.norm())
                    assert err<1e-6,err
                    worst[idx]=max(worst[idx],err)
            assert (pad[:,:3]==-19).all() and (pad[:,-4:]==-19).all()
            assert (buf[:3]==-99).all() and (buf[-3:]==-99).all()
            rows.append(dict(shape=[r,w],times_ms=times,median_ms=[median(t[1:]) for t in times],
                             worst_l2=worst,padding_exact=True))
            p=w+5
            t=torch.arange(r*p,dtype=torch.int32,device='cpu').reshape(r,p)
            dx,dy=[z.to('mps') for z in (((t%31)-14).float()/8,((t%13)-6).float()/4)]
            dest=torch.full((r,p),-99.,device='mps')
            tiles118.tiled[(r,)](dx[:,:w],p,dy[:,:w],p,dest[:,:w],p,w,128)
            digest=hashlib.sha256(dest.cpu().numpy().tobytes()).hexdigest()
            interpreter.append(dict(shape=[r,w],digest=digest))
        print(mode,rows[-1]['median_ms'],dict(ctx.counts))
        return dict(mode=mode,device='mps',fallback='0',rows=rows,calls=dict(ctx.counts),interpreter=interpreter)


if __name__=='__main__':
    mode=sys.argv[1]
    sys.path.insert(0, str(HERE))
    (OUT/f'kernels-{mode}.json').write_text(json.dumps(run(mode),indent=2,allow_nan=False)+'\n')
