from pathlib import Path
from statistics import median
from time import perf_counter
import json
import os
import sys
import numpy as np
import torch
from fixtures import AFFINE,GATE
import metalport
from metalport.cuda_subset import lower

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'outputs/round58'


def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    from metalport.compat import prepare
    base=ROOT/'.cache/round58'
    assert Path(metalport.__file__).resolve().parent==(base/'before' if mode=='before' else ROOT)/'metalport'
    target=base/'caller58.py'
    target.write_text(f'import cupy as cp\naffine=cp.RawKernel({AFFINE!r},"affine")\ngate=cp.RawKernel({GATE!r},"gate")\n')
    sys.path.insert(0,str(base))
    review=prepare(target)['review_count']
    if mode=='before':
        assert not lower(AFFINE,'affine') and not lower(GATE,'gate')
        assert review>0
        return dict(rejected=2,review=review)
    if mode in ('mpsify','TorchDevice'):
        from validation.round41.segment import competitor
        competitor(mode)
        try:
            import caller58
        except ModuleNotFoundError as exc:
            assert exc.name=='cupy'
            return dict(missing=exc.name)
        raise AssertionError("CuPy present, test the actual kernel")
    assert review==0
    rows=[]
    sync=torch.mps.synchronize
    with metalport.enable('mps',root=base,placement=mode) as active:
        import caller58
        cp=caller58.cp
        for name in ('affine','gate'):
            fn=getattr(caller58,name)
            for n,grid,block in ((1,16,32),(65541,1,1),(257,1,64),(8195,6,128),(1048579,32,256)):
                a=(np.arange(n)%19-9).astype(np.float32)*.125
                b=a[::-1].copy()
                scale=np.float32(-.75)
                gold=a*scale+.125 if name=='affine' else np.where(a>0,a*b,-b)
                x,y=cp.asarray(a),cp.asarray(b)
                z=cp.ones(n+2,dtype=cp.float32)
                dst=z[1:n+1]
                args=(x,dst,scale,np.int32(n)) if name=='affine' else (dst,x,y,np.int32(n))
                u,v=torch.from_numpy(a).to('mps'),torch.from_numpy(b).to('mps')
                samples=[[],[]]
                for i in range(7):
                    for j in (i%2,1-i%2):
                        sync()
                        start=perf_counter()
                        if j:
                            fn((grid,),(block,),args)
                        else:
                            result=u*(-.75)+.125 if name=='affine' else torch.where(u>0,u*v,-v)
                        sync()
                        samples[j].append(1000*(perf_counter()-start))
                        if i in (0,6):
                            if j:
                                np.testing.assert_array_equal(z.get(),np.r_[1,gold,1])
                            else:
                                assert result.is_mps
                                np.testing.assert_array_equal(result.cpu().numpy(),gold)
                rows.append(dict(kernel=name,n=n,grid=grid,block=block,exact=True,
                                 first_ms=[x[0] for x in samples],warm_ms=[x[1:] for x in samples],
                                 median_ms=[median(x[1:]) for x in samples]))
        return dict(device='mps',mode=mode,fallback='0',calls=dict(active.counts),rows=rows)


if __name__=='__main__':
    m=sys.argv[1]
    data=run(m)
    print(m,data.get('calls',data))
    (OUT/(m+'.json')).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
