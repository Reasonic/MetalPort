"""Verify two-dimensional launches against NumPy and independently placed MPS controls."""
from pathlib import Path
import json
import sys
import os
from time import perf_counter
from statistics import median

import numpy as np
from fixtures import SOURCES

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
BASE=ROOT/'.cache/round48'
DIR=BASE/'sample'
OUT=ROOT/'outputs/round48'


def example():
    DIR.mkdir(exist_ok=True)
    for key,(code,_) in SOURCES.items():
        (DIR/(key+'.py')).write_text(f'import cupy as cp\nfn=cp.RawKernel({code!r},{key!r})\n')
    sys.path.insert(0,str(DIR))


def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    example()
    if mode in ('mpsify','TorchDevice'):
        sys.path.insert(1,str(ROOT/'validation/round41'))
        from segment import competitor
        competitor(mode)
        try:
            import tiled
        except ModuleNotFoundError as exc:
            assert exc.name=='cupy'
            return dict(missing=exc.name,stage='import')
        raise AssertionError()
    import torch
    import metalport
    from metalport.compat import prepare
    old=mode=='before'
    assert Path(metalport.__file__).resolve().parent==(BASE/'before' if old else ROOT)/'metalport'
    review={k:prepare(DIR/(k+'.py'))['review_count'] for k in SOURCES}
    if old:
        assert min(review.values())>0
        return dict(review=review)
    assert not any(review.values())
    rows=[]
    gen=np.random.default_rng(119)
    sync=torch.mps.synchronize
    with metalport.enable('mps',root=DIR,placement=mode) as active:
        for name in SOURCES:
            m=__import__(name)
            cp=m.cp
            side=SOURCES[name][1]
            block=(side,side)
            for h,w in [(1,1),(1,side+1),(side+1,1),(side,2*side),(side-1,side+1),(257,389),(721,1281)]:
                a,b=gen.standard_normal((2,h,w),dtype=np.float32)
                u=gen.standard_normal(w,dtype=np.float32)
                x,y,p=cp.asarray(a),cp.asarray(b),cp.asarray(u)
                dest=cp.empty((w,h),dtype=cp.float32)
                H,W=np.int32(h),np.int32(w)
                tx,ty,tu=[k._value for k in (x,y,p)]
                buf=dest._value
                if name=='tiled':
                    args=(x,dest,W,H)
                    ref=a.T
                    def native():
                        return buf.copy_(tx.T)
                elif name=='tilebias':
                    args=(dest,x,p,H,W)
                    ref=(a+u).T
                    def native():
                        return torch.add(tx.T,tu[:,None],out=buf)
                else:
                    args=(x,y,dest,W,H)
                    ref=(a-b).T
                    def native():
                        return torch.sub(tx.T,ty.T,out=buf)
                grid=((w+block[0]-1)//block[0],(h+block[1]-1)//block[1])
                ms=[[],[]]
                first=[]
                err=[0.,0.]
                for i in range(9):
                    for j in (i%2,1-i%2):
                        buf.fill_(float('nan'))
                        sync()
                        start=perf_counter()
                        if j:
                            m.fn(grid,block,args)
                            result=buf
                        else:
                            result=native()
                        sync()
                        dt=1000*(perf_counter()-start)
                        (ms[j] if i else first).append(dt)
                        assert result.is_mps and result.dtype==torch.float32
                        if i in (0,8):
                            actual=result.cpu().numpy()
                            np.testing.assert_array_equal(actual,ref)
                            err[j]=max(err[j],float(np.abs(actual-ref).max()))
                rows.append(dict(name=name,hw=[h,w],block=block,grid=grid,max_abs=err,ms=ms,
                                 median_ms=list(map(median,ms)),first_ms=first))
        return dict(device='mps',mode=mode,fallback='0',torch=torch.__version__,rows=rows,calls=dict(active.counts))


if __name__=='__main__':
    mode=sys.argv[1]
    data=run(mode)
    print(mode,data.get('calls',data))
    (OUT/(mode+'.json')).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
