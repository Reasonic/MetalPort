"""Before/after checks and paired MPS timing for packed 3D layouts."""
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
from metalport.cuda_subset import lower
from fixtures import SOURCES,GUIDE

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round69'
BASE=ROOT/'.cache/round69'
DIR=BASE/'src'


def run(mode):
    old=mode=='before'
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    assert Path(metalport.__file__).resolve().parent==(BASE/'before' if old else ROOT)/'metalport'
    DIR.mkdir(exist_ok=True)
    sys.path.insert(0,str(DIR))
    src=DIR/'volume69.py'
    sources=dict(SOURCES,guidance=GUIDE)
    src.write_text('import cupy as cp\n'+''.join(
        f'{name}=cp.RawKernel({text!r},{name!r})\n' for name,text in sources.items()))
    review=prepare(src)['review_count']
    if old:
        assert review and all(lower(s,n) is None for n,s in sources.items())
        return dict(review=review,rejected=list(sources))
    assert not review
    if mode in ('mpsify','TorchDevice'):
        from validation.round41.segment import competitor
        competitor(mode)
        try:
            import volume69
        except ModuleNotFoundError as exc:
            assert exc.name=='cupy'
            return dict(stage='import',missing=exc.name)
        raise AssertionError('Need to benchmark the matched forward')
    return benchmark(mode)


def benchmark(mode):
    sync=torch.mps.synchronize
    with metalport.enable('mps',root=DIR,placement=mode) as ctx:
        start=perf_counter()
        import volume69
        cp=volume69.cp
        setup=1000*(perf_counter()-start)
        rows=[]
        for name in SOURCES:
            for x,y,z in [(1,1,1),(7,5,3),(65,33,17),(240,5,48),(513,41,49)]:
                n=x*y*z
                def values(*shape):
                    data=np.arange(np.prod(shape),dtype=np.int32).reshape(shape)
                    return (data%29-14).astype(np.float32)*.125
                def device(a):
                    return torch.from_numpy(a).to('mps')
                w,h,d=map(np.int32,(x,y,z))
                if name=='volumetric':
                    a,b,c=values(z,y,x),values(z),values(y,x)
                    ref=(a+b[:,None,None])*c
                    u,v,s=map(device,(a,b,c))
                    inputs=(cp.ndarray(u),cp.ndarray(v),cp.ndarray(s))
                    dims=(d,h,w)
                    def native():
                        return torch.mul(u+v[:,None,None],s,out=control)
                elif name=='move3':
                    a=values(z,y,x)
                    ref=a.transpose(1,0,2)
                    u=device(a)
                    inputs=(cp.ndarray(u),)
                    dims=(w,d,h)
                    def native():
                        return control.copy_(u.transpose(0,1))
                else:
                    a,b=values(x,z,y),values(x,z)
                    ref=np.abs(a+.5*b[:,:,None]).transpose(2,0,1)
                    u,v=map(device,(a,b))
                    inputs=(cp.ndarray(u),cp.ndarray(v),np.float32(.5))
                    dims=(h,w,d)
                    def native():
                        return torch.abs((u+.5*v[:,:,None]).permute(2,0,1),out=control)
                control=torch.empty(ref.shape,device='mps')
                fn=getattr(volume69,name)
                for block in [(8,4,2),(32,2,2),(16,1,8)]:
                    grid=tuple((size-1)//b+1 for size,b in zip((x,y,z),block))
                    dst=cp.empty(ref.shape,dtype=cp.float32)
                    args=(dst,*inputs,*dims) if name=='move3' else (*inputs,dst,*dims)
                    def translated():
                        fn(grid,block,args)
                        return dst._value
                    stamps=[[],[]]
                    for i in range(10):
                        control.fill_(torch.nan)
                        dst._value.fill_(torch.nan)
                        for j in (i%2,1-i%2):
                            sync()
                            t=perf_counter()
                            result=(native if not j else translated)()
                            sync()
                            stamps[j].append(1000*(perf_counter()-t))
                            assert result.is_mps and result.dtype==torch.float32
                            if i in (0,9):
                                np.testing.assert_array_equal(result.cpu().numpy(),ref)
                    rows.append(dict(name=name,xyz=[x,y,z],block=block,grid=grid,exact=True,
                                     first_ms=[s[0] for s in stamps],warm_ms=[s[1:] for s in stamps],
                                     median_ms=[median(s[1:]) for s in stamps]))
        print(mode,len(rows),ctx.counts['cuda_subset/volume'])
        return dict(mode=mode,device='mps',fallback='0',setup_ms=setup,rows=rows,calls=dict(ctx.counts))


if __name__=='__main__':
    mode=sys.argv[1]
    (OUT/f'{mode}.json').write_text(json.dumps(run(mode),indent=2,allow_nan=False)+'\n')
