"""Before/after checks and paired MPS timing for uniform shared phases."""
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
from fixtures import SOURCES

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round85'
BASE=ROOT/'.cache/round85'
DIR=BASE/'src'


def run(mode):
    old=mode=='before'
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    assert Path(metalport.__file__).resolve().parent==(BASE/'before' if old else ROOT)/'metalport'
    DIR.mkdir(exist_ok=True)
    sys.path.insert(0,str(DIR))
    src=DIR/'phased85.py'
    sources=SOURCES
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
            import phased85
        except ModuleNotFoundError as exc:
            assert exc.name=='cupy'
            return dict(stage='import',missing=exc.name)
        raise AssertionError('Need to benchmark the matched forward')
    return benchmark(mode)


def benchmark(mode):
    import hashlib
    prior=ROOT/'outputs/round82/384x640x17x20-5-5-source.npy'
    assert hashlib.sha256(prior.read_bytes()).hexdigest()==json.loads(prior.with_suffix('.json').read_bytes())['sha256']
    z=np.load(prior,allow_pickle=False).reshape(-1)
    part=ROOT/'.cache/round84/q.raw'
    digest=json.loads((ROOT/'evidence/round84/results.json').read_bytes())['manifest']['q']['reference']['sha256']
    assert hashlib.sha256(part.read_bytes()).hexdigest()==digest
    q=np.fromfile(part,dtype=np.float32)
    sync=torch.mps.synchronize
    rows=[]
    with metalport.enable('mps',root=DIR,placement=mode) as active:
        start=perf_counter()
        import phased85
        setup=perf_counter()-start
        cp=phased85.cp
        for name,tile in [('cascade',64),('pingpong',128)]:
            fn=getattr(phased85,name)
            for n in (1,tile-1,tile,tile+1,4093,len(q),len(z),1048591):
                a=q.copy() if n==len(q) else z.copy() if n==len(z) else (np.arange(n,dtype=np.float32)%31-15)*.25
                b=np.roll(a,3)
                groups=(n+tile-1)//tile
                pad=tile*groups-n
                def evaluate(x,y,ref):
                    def padded(t,value):
                        if not pad:
                            return t.reshape(-1,tile)
                        r=np.pad(t,(0,pad),constant_values=value) if ref else torch.cat((t,t.new_full((pad,),value)))
                        return r.reshape(-1,tile)
                    def reverse(t):
                        return t[:,::-1] if ref else t.flip(1)
                    def shift(t):
                        return np.roll(t,-1,axis=1) if ref else t.roll(-1,1)
                    if name=='cascade':
                        row=padded(x-y,-1.)
                        result=reverse(shift(row)+row)-row
                    else:
                        row=reverse(padded(x,1.))+padded(y,0.)
                        result=shift(row-shift(row))+reverse(row)*.5
                    return result.reshape(-1)[:n]
                gold=evaluate(a,b,True)
                u,v=[torch.from_numpy(t).to('mps') for t in (a,b)]
                x,y=cp.ndarray(u),cp.ndarray(v)
                for offset in (0,3):
                    host=np.full(n+offset+2,-512.,np.float32)
                    buf=cp.asarray(host.copy())
                    dst=buf[offset:offset+n]
                    host[offset:offset+n]=gold
                    samples=[[],[]]
                    for k in range(8):
                        for j in (k%2,1-k%2):
                            dst._value.fill_(float('nan'))
                            sync()
                            t=perf_counter()
                            if j:
                                fn((groups,),(tile,),(x,y,dst,np.int32(n)))
                            else:
                                dst._value.copy_(evaluate(u,v,False))
                            sync()
                            samples[j].append(1000*(perf_counter()-t))
                            assert dst._value.is_mps
                            np.testing.assert_array_equal(buf.get(),host)
                    rows.append(dict(kernel=name,n=n,offset=offset,exact=True,latent=n==len(z),projection=n==len(q),
                                     median_ms=[median(s[1:]) for s in samples],
                                     warm_ms=[s[1:] for s in samples],first_ms=[s[0] for s in samples]))
        return dict(mode=mode,device='mps',fallback='0',setup_s=setup,rows=rows,calls=dict(active.counts))


if __name__=='__main__':
    mode=sys.argv[1]
    (OUT/f'{mode}.json').write_text(json.dumps(run(mode),indent=2,allow_nan=False)+'\n')
