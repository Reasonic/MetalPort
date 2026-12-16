"""Launch-specialized Triton vector loops with independent host arithmetic."""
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
from metalport.runtime import Unsupported

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round96'
BASE=ROOT/'.cache/round96'
DIR=BASE/'src'
sys.path.append(str(ROOT))
from fixtures import TRITON


def run(mode):
    old=mode=='before'
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    assert Path(metalport.__file__).resolve().parent==(BASE/'before' if old else ROOT)/'metalport'
    DIR.mkdir(exist_ok=True)
    sys.path.insert(0,str(DIR))
    src=DIR/'counted96.py'
    src.write_text(TRITON)
    review=prepare(src)['review_count']
    if old:
        assert review
        return dict(review=review)
    assert not review
    if mode in ('mpsify','TorchDevice'):
        from validation.round41.segment import competitor
        competitor(mode)
        try:
            import counted96
        except ModuleNotFoundError as exc:
            assert exc.name=='triton'
            return dict(stage='import',missing=exc.name)
        raise AssertionError('Need to measure a matched execution')
    return benchmark(mode)


def inputs():
    paths=[('wan','round82/384x640x17x20-5-5-source.npy'),
           ('hunyuan','round89/224x384x17x20-89-source.npy')]
    for tag,path in paths:
        file=OUT.parent/path
        assert hashlib.sha256(file.read_bytes()).hexdigest()==json.loads(file.with_suffix('.json').read_bytes())['sha256']
        a=np.load(file,allow_pickle=False).astype(np.float32)
        yield tag,a.reshape(-1,a.shape[-1])
    for h,w in ((1,1),(7,17),(8,16),(9,17),(23,177),(1023,1025)):
        yield 'synthetic',((np.arange(h*w,dtype=np.float32)%31-15)*.125).reshape(h,w)


def benchmark(mode):
    sync=torch.mps.synchronize
    rows=[]
    with metalport.enable('mps',root=DIR,placement=mode) as active:
        start=perf_counter()
        import counted96
        setup=perf_counter()-start
        for tag,arr in inputs():
            a=arr.reshape(-1)
            n=len(a)
            for offset in (0,3):
                src=torch.from_numpy(np.pad(a,(offset,2),constant_values=-77.)).to('mps')
                x=src[offset:-2]
                buf=torch.full((n+offset+2,),-55.,device='mps')
                out=buf[offset:-2]
                cases=[('relax',s,neg,d) for s in (3,12) for neg in (True,False) for d in (True,False)]
                cases+=[('zigzag',s,r,None) for s in (7,16) for r in (True,False)]
                for name,stop,flag,decay in cases:
                    def formula(v):
                        r=v
                        if name=='relax':
                            r=v*-1. if flag else v
                            for j in range(stop):
                                r=r*.5+v if decay else r*.25-v
                        else:
                            for j in range(1,stop,2):
                                r=r+v*.25 if j%4==1 else r*.5-v
                            r=r+v if flag else r*.5
                        return r
                    gold=formula(a)
                    samples=[[],[]]
                    for k in range(8):
                        for j in (k%2,1-k%2):
                            out.fill_(float('nan'))
                            sync()
                            start=perf_counter()
                            if j==0:
                                result=formula(x)
                            else:
                                grid=lambda meta: ((meta['n']+meta['B']-1)//meta['B'],)
                                if name=='relax':
                                    counted96.relax[grid](x,out,n,128,STEPS=stop,NEG=flag,DECAY=decay)
                                else:
                                    counted96.zigzag[grid](x,out,n,stop,flag,B=128)
                                result=out
                            sync()
                            samples[j].append(1000*(perf_counter()-start))
                            assert result.is_mps and result.dtype==torch.float32
                            np.testing.assert_array_equal(result.cpu().numpy(),gold)
                    assert (buf[:offset]==-55.).all() and (buf[-2:]==-55.).all()
                    rows.append(dict(tag=tag,kernel=name,n=n,stop=stop,flag=flag,decay=decay,offset=offset,exact=True,
                                     first_ms=[s[0] for s in samples],warm_ms=[s[1:] for s in samples],
                                     median_ms=[median(s[1:]) for s in samples]))
                np.testing.assert_array_equal(x.cpu().numpy(),a)
        rejected=0
        for stop in (0,-1,True,1.,17,2**33):
            dst=torch.full((5,),-1.,device='mps')
            with torch.no_grad():
                try:
                    counted96.relax[(1,)](torch.ones_like(dst),dst,5,8,stop,True,False)
                except Unsupported:
                    assert (dst==-1.).all()
                    rejected+=1
        assert rejected==6
        return dict(mode=mode,device='mps',fallback='0',setup_s=setup,rows=rows,
                    rejected=rejected,calls=dict(active.counts))


if __name__=='__main__':
    mode=sys.argv[1]
    (OUT/f'{mode}.json').write_text(json.dumps(run(mode),indent=2,allow_nan=False)+'\n')
