"""Mixed arities, export aliases and reordered source files."""
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
import torch

from fixtures import write, CALLER
from validation.round47.fixtures import tree

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'.cache/round53'
OUT=ROOT/'outputs/round53'


def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    paths=write(BASE/'sources')
    (BASE/'caller53.py').write_text(CALLER)
    sys.path.insert(0,str(BASE))
    if mode in ('mpsify','TorchDevice'):
        from torch.utils.cpp_extension import load
        from validation.round41.segment import competitor
        competitor(mode)
        import caller53
        from torch.utils.cpp_extension import CUDA_HOME
        assert caller53.load is load and CUDA_HOME is None
        return dict(original_loader=True,cuda_home=False)
    import metalport
    from metalport.runtime import Unsupported
    assert Path(metalport.__file__).resolve().parent==(BASE/'before' if mode=='before' else ROOT)/'metalport'
    with metalport.enable('cpu' if mode=='before' else 'mps',root=BASE,placement='source' if mode=='before' else mode) as ctx:
        import caller53
        t=perf_counter()
        if mode=='before':
            try:
                caller53.files(paths)
            except Unsupported as e:
                return dict(rejected=str(e))
            raise AssertionError('expected rejection')
        mod=caller53.files(paths)
        setup=perf_counter()-t
        gen=torch.Generator().manual_seed(80)
        sync=torch.mps.synchronize
        rows=[]
        for n in (1,255,256,257,65539,1048576):
            a,b=[torch.randint(-32,32,(n,),generator=gen).float()/8 for _ in range(2)]
            x,y=a.to('mps'),b.to('mps')
            def pipeline():
                return mod.reduce_blocks(mod.transform(mod.combine(x,y)))
            def native():
                z=y+.25*(x-y)
                return torch.nn.functional.pad(z*z-1.5,(0,-n%256)).reshape(-1,256).sum(1)
            c=b+.25*(a-b)
            ref=tree(torch.nn.functional.pad(c*c-1.5,(0,-n%256)),256,torch.add).flatten()
            samples=[[],[]]
            for i in range(9):
                for j in (i%2,1-i%2):
                    sync()
                    t=perf_counter()
                    out=(native,pipeline)[j]()
                    sync()
                    samples[j].append(1000*(perf_counter()-t))
                    assert out.is_mps
                    torch.testing.assert_close(out.cpu(),ref,atol=0,rtol=0)
            assert torch.equal(x.cpu(),a) and torch.equal(y.cpu(),b)
            rows.append(dict(n=n,exact=True,first_ms=[v[0] for v in samples],
                             median_ms=[median(v[1:]) for v in samples],warm_ms=[v[1:] for v in samples]))
        return dict(device='mps',mode=mode,fallback='0',setup_s=setup,rows=rows,calls=dict(ctx.counts))


if __name__=='__main__':
    key=sys.argv[1]
    data=run(key)
    print(key,data.get('calls',data))
    (OUT/(key+'.json')).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
