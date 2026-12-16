"""Checked wrappers and Triton register loops with synchronized controls."""
import hashlib
import json
import os
from pathlib import Path
import sys
from statistics import median
from time import perf_counter

import numpy as np
import torch
import metalport
from metalport.compat import prepare
from metalport.vector import _single
from fixtures import TRITON,DECL,PLANE,SINGLE,VOLUME

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round71'
DIR=ROOT/'.cache/round71/src'
sys.path.append(str(ROOT))
from validation.round33.fixtures import CALLER


def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    DIR.mkdir(exist_ok=True)
    sys.path.insert(0,str(DIR))
    for file,source in [('iterate',TRITON),('wrapper71',CALLER)]:
        path=DIR/(file+'.py')
        path.write_text(source)
        review=prepare(path)['review_count']
        if file=='iterate':
            assert not review
        else:
            assert review>0  # Dynamic source arguments are checked by the runtime loader.
    if mode in ('TorchDevice','mpsify'):
        from validation.round41.segment import competitor
        competitor(mode)
        try:
            import iterate
        except ModuleNotFoundError as exc:
            assert exc.name=='triton'
            return dict(missing=exc.name,stage='Triton import')
        raise AssertionError('Matched Triton execution needed')
    rows=[]
    sync=torch.mps.synchronize
    with metalport.enable('mps',root=DIR,placement=mode) as ctx:
        start=perf_counter()
        import iterate,wrapper71
        plane=wrapper71.checked(DECL,PLANE,'combine').combine
        volume=wrapper71.checked(SINGLE,VOLUME,'transform').transform
        setup=perf_counter()-start
        data=OUT.parent/'round70/384x640x17x20-5-5-source.npy'
        assert hashlib.sha256(data.read_bytes()).hexdigest()==json.loads(data.with_suffix('.json').read_bytes())['sha256']
        contexts=torch.from_numpy(np.load(data,allow_pickle=False)).float().flatten()
        for name in ('series','refine','combine','transform'):
            for shape in [(1,1,1),(5,13,63),(48,5,960),(17,127,509)]:
                n=shape[0]*shape[1]*shape[2]
                transfer=shape==(48,5,960)
                v=contexts if transfer else (torch.arange(n)%31-15).float()/16
                if name=='refine':
                    v=1.+v.abs().clamp_max(1.)*.25
                if name=='series' and transfer:
                    v=v.clamp(-1.,1.)
                host=v.view(shape if name=='transform' else (-1,shape[-1]))
                other=host.flip(-1)
                x,y=host.to('mps'),other.to('mps')
                out=torch.empty_like(x)
                if name in ('series','refine'):
                    op=getattr(iterate,name)
                    def compiled():
                        op[((n+127)//128,)](x,out,n,128)
                        return out
                    def native():
                        return formula(x,y)
                    def staged():
                        spec=op.variants[0][0]
                        return out.copy_(_single(out,{'x':x},spec[5],spec[6][0][1],None,False))
                    calls=[native,compiled,staged]
                else:
                    op=plane if name=='combine' else volume
                    def compiled():
                        return op(x,y) if name=='combine' else op(x)
                    def native():
                        return formula(x,y)
                    calls=[native,compiled]
                def formula(a,b):
                    if name=='series':
                        f=a
                        for j in range(1,5):
                            f=f*a+j
                        return f
                    if name=='refine':
                        f=a*0.+1.
                        for j in range(3):
                            f=f*(1.5-.5*a*f*f)
                        return f
                    if name=='combine':
                        return b-a*.5
                    return torch.where(a<0,a*.125,a)
                gold=formula(host,other)
                samples=[[] for _ in calls]
                worst=0.
                for i in range(10):
                    for tick in range(len(calls)):
                        j=(i+tick)%len(calls)
                        sync()
                        t=perf_counter()
                        result=calls[j]()
                        sync()
                        samples[j].append(1000*(perf_counter()-t))
                        assert result.is_mps and result.shape==gold.shape and result.dtype==gold.dtype
                        if i in (0,9):
                            diff=float((result.cpu()-gold).abs().max())
                            assert diff<=1e-6,(name,diff)
                            worst=max(worst,diff)
                rows.append(dict(name=name,elements=n,wan=transfer,max_abs=worst,
                    first_ms=[s[0] for s in samples],warm_ms=[s[1:] for s in samples],
                    median_ms=[median(s[1:]) for s in samples]))
        print(mode,len(rows),dict(ctx.counts))
        return dict(mode=mode,device='mps',fallback='0',setup_s=setup,loader_reviews=review,calls=dict(ctx.counts),rows=rows)


if __name__=='__main__':
    mode=sys.argv[1]
    (OUT/f'{mode}.json').write_text(json.dumps(run(mode),indent=2,allow_nan=False)+'\n')
