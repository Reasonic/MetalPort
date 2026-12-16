"""Checked tensor extension launches and static specialization."""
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
from metalport.runtime import Unsupported

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round86'
BASE=ROOT/'.cache/round86'
DIR=BASE/'src'
sys.path.append(str(ROOT))
from fixtures import wrapper,DECL,TRITON
from validation.round33.fixtures import CALLER


def run(mode):
    old=mode=='before'
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    assert Path(metalport.__file__).resolve().parent==(BASE/'before' if old else ROOT)/'metalport'
    DIR.mkdir(exist_ok=True)
    sys.path.insert(0,str(DIR))
    src=DIR/'branches86.py'
    src.write_text(TRITON)
    (DIR/'ext86.py').write_text(CALLER)
    review=prepare(src)['review_count']
    if old:
        rejected=[]
        for name in ('cascade','pingpong'):
            try:
                resolve(DECL,wrapper(name),['apply_tile'],{})
            except Unsupported:
                rejected.append(name)
        assert review and len(rejected)==2
        return dict(review=review,rejected=rejected)
    assert not review
    if mode in ('mpsify','TorchDevice'):
        from validation.round41.segment import competitor
        competitor(mode)
        try:
            import branches86
        except ModuleNotFoundError as exc:
            assert exc.name=='triton'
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
        import ext86,branches86
        funcs={key:ext86.checked(DECL,wrapper(key),'apply_tile').apply_tile for key in ('cascade','pingpong')}
        setup=perf_counter()-start
        for name,tile in [('cascade',64),('pingpong',128),('alternate',128),('taper',128)]:
            for n in (1,tile-1,tile,tile+1,4093,len(q),len(z),1048591):
                a=q.copy() if n==len(q) else z.copy() if n==len(z) else (np.arange(n,dtype=np.float32)%31-15)*.25
                b=np.roll(a,3)
                groups=(n+tile-1)//tile
                pad=tile*groups-n
                def evaluate(x,y,ref):
                    if name=='alternate':
                        r=x
                        for j in range(1,7):
                            r=r*.5+x if j%2==0 else r-x*.25
                        return r
                    if name=='taper':
                        r=x
                        for j in range(8,0,-2):
                            r=(r+x if j>4 else r*.5)+x
                        return r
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
                for offset in (0,3):
                    u,v=[torch.from_numpy(np.pad(t,(offset,2),constant_values=-512.)).to('mps')[offset:offset+n] for t in (a,b)]
                    dst=torch.full((n+4,),-512.,device='mps')
                    samples=[[],[]]
                    for k in range(8):
                        for j in (k%2,1-k%2):
                            dst[offset:offset+n].fill_(float('nan'))
                            sync()
                            t=perf_counter()
                            if not j:
                                out=evaluate(u,v,False)
                            elif name in funcs:
                                out=funcs[name](v,u)
                            else:
                                out=dst[offset:offset+n]
                                getattr(branches86,name)[(groups,)](u,out,n,128)
                            sync()
                            samples[j].append(1000*(perf_counter()-t))
                            assert out.is_mps and out.dtype==torch.float32
                            np.testing.assert_array_equal(out.cpu().numpy(),gold)
                    assert (dst[:offset]==-512.).all() and (dst[offset+n:]==-512.).all()
                    np.testing.assert_array_equal(u.cpu().numpy(),a)
                    np.testing.assert_array_equal(v.cpu().numpy(),b)
                    rows.append(dict(kernel=name,n=n,offset=offset,exact=True,latent=n==len(z),projection=n==len(q),
                                     median_ms=[median(s[1:]) for s in samples],
                                     warm_ms=[s[1:] for s in samples],first_ms=[s[0] for s in samples]))
        return dict(mode=mode,device='mps',fallback='0',setup_s=setup,rows=rows,calls=dict(active.counts))


if __name__=='__main__':
    mode=sys.argv[1]
    (OUT/f'{mode}.json').write_text(json.dumps(run(mode),indent=2,allow_nan=False)+'\n')
