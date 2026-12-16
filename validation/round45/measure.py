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
BASE=ROOT/'.cache/round45'
DIR=BASE/'sample'
OUT=ROOT/'outputs/round45'


def example():
    DIR.mkdir(exist_ok=True)
    for key,code in SOURCES.items():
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
            import mix2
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
            for h,w,block in [(1,1,(4,8)),(1,29,(8,4)),(37,1,(8,8)),(32,48,(16,8)),
                              (31,67,(7,5)),(257,389,(16,8)),(721,1281,(32,8))]:
                a,b=gen.standard_normal((2,h,w),dtype=np.float32)
                u,v=gen.standard_normal(w,dtype=np.float32),gen.standard_normal(h,dtype=np.float32)
                x,y=cp.asarray(a),cp.asarray(b)
                p,q=cp.asarray(u),cp.asarray(v)
                dest=cp.empty((w,h) if name=='mxpose' else (h,w),dtype=cp.float32)
                H,W=np.int32(h),np.int32(w)
                tx,ty,tu,tv=[k._value for k in (x,y,p,q)]
                buf=dest._value
                if name=='mix2':
                    args=(x,y,np.float32(-.75),dest,W,H)
                    z=a-.75*b
                    ref=np.where(z<0,z*.125,z)
                    def native():
                        z=tx-.75*ty
                        return torch.where(z<0,z*.125,z,out=buf)
                elif name=='mxpose':
                    args=(dest,x,H,W)
                    ref=a.T
                    def native():
                        return buf.copy_(tx.T)
                elif name=='affine2':
                    args=(x,p,q,dest,H,W)
                    ref=(a+u)*v[:,None]
                    def native():
                        return torch.mul(tx+tu,tv[:,None],out=buf)
                else:
                    args=(x,y,dest,W,H)
                    ref=a.reshape(w,h).T-b
                    def native():
                        return torch.sub(tx.view(w,h).T,ty,out=buf)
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
                            np.testing.assert_allclose(actual,ref,rtol=2e-6,atol=2e-6,equal_nan=False)
                            err[j]=max(err[j],float(np.abs(actual-ref).max()))
                rows.append(dict(name=name,hw=[h,w],block=block,grid=grid,max_abs=err,ms=ms,
                                 median_ms=list(map(median,ms)),first_ms=first))
        return dict(device='mps',mode=mode,fallback='0',torch=torch.__version__,rows=rows,calls=dict(active.counts))


if __name__=='__main__':
    mode=sys.argv[1]
    data=run(mode)
    print(mode,data.get('calls',data))
    (OUT/(mode+'.json')).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
