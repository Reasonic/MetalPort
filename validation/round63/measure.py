"""Checked dynamic launches, before/after, controls and matched timings."""
from pathlib import Path
import json
import os
import sys
from statistics import median
from time import perf_counter

import numpy as np
import torch
import metalport
from metalport.runtime import Unsupported

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'.cache/round63'
OUT=ROOT/'outputs/round63'
DIR=BASE/'src'
sys.path.append(str(ROOT))
from fixtures import SOURCES, WRAPPER, POINT, DECL, CPP
from validation.round33.fixtures import CALLER
from validation.round47.fixtures import tree


def run(mode):
    old=mode=='before'
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    assert Path(metalport.__file__).resolve().parent==(BASE/'before' if old else ROOT)/'metalport'
    DIR.mkdir(exist_ok=True)
    sys.path.insert(0,str(DIR))
    from metalport.compat import prepare
    target=DIR/'launch63.py'
    target.write_text('import cupy as cp\n'+''.join(
        f'{name}=cp.RawKernel({source!r},{name!r})\n' for name,source in SOURCES.items()))
    (DIR/'extension63.py').write_text(CALLER)
    review=prepare(target)['review_count']
    if mode in ('mpsify','TorchDevice'):
        from validation.round41.segment import competitor
        competitor(mode)
        try:
            import launch63
        except ModuleNotFoundError as exc:
            assert exc.name=='cupy'
            return dict(stage='import',missing=exc.name)
        raise AssertionError('Matched kernel execution needed')
    if old:
        from metalport.cuda_subset import lower
        assert review and all(lower(s,n) is None for n,s in SOURCES.items())
    else:
        assert not review
    rows=[]
    sync=torch.mps.synchronize
    with metalport.enable('mps',root=DIR,placement='source' if old else mode) as ctx:
        import extension63
        wrappers={}
        rejected=[]
        t=perf_counter()
        for name,decl,src in [('partial',DECL,WRAPPER),('contrast',CPP,POINT)]:
            try:
                wrappers[name]=getattr(extension63.checked(decl,src,name),name)
            except Unsupported:
                if not old:
                    raise
                rejected.append(name)
        if old:
            assert len(rejected)==2
            return dict(review=review,rejected=rejected,kernels=len(SOURCES))
        import launch63
        cp=launch63.cp
        setup=1000*(perf_counter()-t)
        for name in [*SOURCES,*wrappers]:
            reduction=name in ('blocks','dotpair','partial')
            widths=([256] if name=='partial' else [64] if name=='contrast' else
                    [2,32,128,256,1024] if reduction else [1,7,32,127,256])
            for b in widths:
                for n in (1,b+1,1048583):
                    grid=(n+b-1)//b
                    a=(np.arange(n)%19-9).astype(np.float32)*.125
                    c=(np.arange(n)%11-5).astype(np.float32)*.25
                    pad=grid*b-n
                    if reduction:
                        gold=tree(np.pad(a*c if name=='dotpair' else a,(0,pad)),b,np.add)
                    elif name=='reflect':
                        gold=np.pad(a,(0,pad),constant_values=-.25).reshape(-1,b)[:,::-1].flatten()[:n]
                    else:
                        p=np.pad(a*a,(0,pad)).reshape(-1,b)
                        gold=np.abs(np.roll(p,-1,axis=1)-p).flatten()[:n]
                    u,v=torch.from_numpy(a).to('mps'),torch.from_numpy(c).to('mps')
                    def native():
                        val=u*v if name=='dotpair' else u.square() if name in ('edge','contrast') else u
                        tail=val.new_full((pad,),-.25 if name=='reflect' else 0.)
                        p=(torch.cat((val,tail)) if pad else val).view(-1,b)
                        if reduction:
                            return p.sum(1)
                        out=p.flip(1) if name=='reflect' else (p.roll(-1,1)-p).abs()
                        return out.flatten()[:n]
                    if name in wrappers:
                        def candidate():
                            return wrappers[name](u)
                    else:
                        x,y=cp.asarray(a),cp.asarray(c)
                        z=cp.ones(len(gold)+2,dtype=cp.float32)
                        dst=z[1:len(gold)+1]
                        args=((x,y) if name=='dotpair' else (x,))+(dst,np.int32(n))
                        fn=getattr(launch63,name)
                        def candidate():
                            fn((grid,),(b,),args,shared_mem=4*b)
                            return dst._value
                    samples=[[],[]]
                    for i in range(6):
                        for j in (i%2,1-i%2):
                            sync()
                            t=perf_counter()
                            result=(native,candidate)[j]()
                            sync()
                            samples[j].append(1000*(perf_counter()-t))
                            if i in (0,5):
                                assert result.is_mps
                                np.testing.assert_array_equal(result.cpu().numpy(),gold,err_msg=str((name,b,n,i,j)))
                                if j and name not in wrappers:
                                    np.testing.assert_array_equal(z.get(),np.r_[1,gold,1])
                    rows.append(dict(name=name,b=b,n=n,exact=True,first_ms=[s[0] for s in samples],
                                     warm_ms=[s[1:] for s in samples],median_ms=[median(s[1:]) for s in samples]))
        return dict(mode=mode,device='mps',fallback='0',rows=rows,setup_ms=setup,calls=dict(ctx.counts))


if __name__=='__main__':
    mode=sys.argv[1]
    result=run(mode)
    (OUT/(mode+'.json')).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    print(mode,len(result.get('rows',[])),result.get('calls',{}))
