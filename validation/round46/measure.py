"""Check one output per CUDA block against an independent NumPy reduction tree."""
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import numpy as np
from fixtures import SOURCES

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
BASE=ROOT/'.cache/round46'
DIR=BASE/'sample'
OUT=ROOT/'outputs/round46'


def inputs():
    DIR.mkdir(exist_ok=True)
    for k,s in SOURCES.items():
        (DIR/('r46_'+k+'.py')).write_text(f'import cupy as cp\nfn=cp.RawKernel({s!r},{k!r})\n')
    sys.path.insert(0,str(DIR))


def tree(x,size,op):
    x=x.reshape(-1,size)
    while x.shape[1]>1:
        left,right=np.split(x,2,axis=1)
        x=op(left,right)
    return x[:,0]


def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    inputs()
    if mode in ('mpsify','TorchDevice'):
        sys.path.insert(1,str(ROOT/'validation/round41'))
        from segment import competitor
        competitor(mode)
        try:
            import r46_blocks
        except ModuleNotFoundError as err:
            assert err.name=='cupy'
            return dict(missing=err.name,stage='import')
        raise AssertionError()
    import torch
    import metalport
    from metalport.compat import prepare
    old=mode=='before'
    assert Path(metalport.__file__).resolve().parent==(BASE/'before' if old else ROOT)/'metalport'
    review={k:prepare(DIR/('r46_'+k+'.py'))['review_count'] for k in SOURCES}
    if old:
        assert min(review.values())>0
        return dict(review=review)
    assert not any(review.values())
    sync=torch.mps.synchronize
    rows=[]
    rng=np.random.default_rng(108)
    with metalport.enable('mps',root=DIR,placement=mode) as active:
        for name,B in [('blocks',256),('dotpair',128),('peak',64),('low',64),('energy',128)]:
            module=__import__('r46_'+name)
            cp=module.cp
            cases=[1,B-1,B,B+1,4097,1048587] if name!='energy' else [128,4096,1048576]
            for n in cases:
                x,y=rng.standard_normal((2,n),dtype=np.float32)
                tail=-n%B
                groups=(n+tail)//B
                fill=np.float32({'peak':-100.,'low':100.}.get(name,0.))
                if name=='peak':
                    x=-np.abs(x)-1
                elif name=='low':
                    x=np.abs(x)+1
                a,b=cp.asarray(x),cp.asarray(y)
                u,v=a._value,b._value
                dst=cp.empty(groups,dtype=cp.float32)
                buf=dst._value
                length=np.int32(n)
                args={'blocks':(a,dst,length),'dotpair':(a,b,dst,length),
                      'peak':(dst,a,fill,length),'low':(dst,a,fill,length),'energy':(a,dst)}[name]
                data=x*y if name=='dotpair' else x*x if name=='energy' else x
                padded=np.pad(data,(0,tail),constant_values=fill)
                op={'peak':np.maximum,'low':np.minimum}.get(name,np.add)
                ref=tree(padded,B,op)
                oracle=op.reduce(padded.reshape(-1,B).astype(np.float64),axis=1)
                reduce={'peak':torch.amax,'low':torch.amin}.get(name,torch.sum)
                def native():
                    z=u*v if name=='dotpair' else u*u if name=='energy' else u
                    if tail:
                        z=torch.cat((z,z.new_full((tail,),float(fill))))
                    return reduce(z.view(-1,B),dim=1,out=buf)
                ms=[[],[]]
                first=[]
                error=[0.,0.]
                same=True
                for i in range(9):
                    for j in (i%2,1-i%2):
                        buf.fill_(float('nan'))
                        sync()
                        start=perf_counter()
                        if j:
                            module.fn((groups,),(B,),args)
                        else:
                            native()
                        sync()
                        dt=1000*(perf_counter()-start)
                        (ms[j] if i else first).append(dt)
                        assert buf.is_mps and buf.dtype==torch.float32
                        if i in (0,8):
                            result=buf.cpu().numpy()
                            np.testing.assert_allclose(result,oracle,rtol=2e-6,atol=2e-5,equal_nan=False)
                            error[j]=max(error[j],float(np.abs(result-oracle).max()))
                            if j:
                                same=same and np.array_equal(result,ref)
                                np.testing.assert_array_equal(result,ref)
                rows.append(dict(kernel=name,n=n,groups=groups,block=B,ms=ms,median_ms=list(map(median,ms)),
                                 first_ms=first,max_abs_vs_fp64=error,tree_exact=bool(same)))
        return dict(mode=mode,device='mps',fallback='0',torch=torch.__version__,rows=rows,calls=dict(active.counts))


if __name__=='__main__':
    mode=sys.argv[1]
    r=run(mode)
    print(mode,r.get('calls',r))
    (OUT/(mode+'.json')).write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
