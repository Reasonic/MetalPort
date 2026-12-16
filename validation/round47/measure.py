"""Fresh process per placement. Measure extension loading separately from execution."""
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
sys.path.append(str(Path(__file__).resolve().parents[2]))
from validation.round33.fixtures import CALLER
from fixtures import tree
from fixtures import DECL,COMPACT,BINARY,DIRECT,FILES,UNBOUNDED

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'.cache/round47'
OUT=ROOT/'outputs/round47'


def run(mode):
    old=mode=='before'
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    assert Path(metalport.__file__).resolve().parent==(BASE/'before' if old else ROOT)/'metalport'
    d=BASE/'sample'
    d.mkdir(exist_ok=True)
    paths=[d/'entry.cpp',d/'op.cu']
    for p,s in zip([*paths,d/'caller47.py'],[FILES,UNBOUNDED,CALLER]):
        p.write_text(s)
    sys.path.insert(0,str(d))
    rows=[]
    setup={}
    gen=torch.Generator().manual_seed(185)
    with metalport.enable('mps',root=d,placement='source' if old else mode) as active:
        import caller47
        for name,b,load in [('partial',256,lambda:caller47.checked(DECL,COMPACT,'partial').partial),
                            ('product',128,lambda:caller47.checked(BINARY,DIRECT,'product').product),
                            ('norm',128,lambda:caller47.files(paths).norm)]:
            start=perf_counter()
            try:
                fn=load()
            except Unsupported:
                if not old:
                    raise
                rows.append(dict(name=name,rejected=True))
                continue
            assert not old
            setup[name]=1000*(perf_counter()-start)
            for n in ([b,4096,1048576] if name=='norm' else [1,b-1,b,b+1,4099,1048587]):
                a,c=torch.randn(2,n,generator=gen)
                data=a*c if name=='product' else a*a if name=='norm' else a
                ref=tree(np.pad(data.numpy(),(0,-n%b)),b,np.add)
                x,y=a.to('mps'),c.to('mps')
                args=(x,y) if name=='product' else (x,)
                def native():
                    z=x*y if name=='product' else x*x if name=='norm' else x
                    if n%b:
                        z=torch.cat((z,z.new_zeros(-n%b)))
                    return z.view(-1,b).sum(1)
                first=[]
                ms=[[],[]]
                err=0.
                for i in range(9):
                    for j in (i%2,1-i%2):
                        torch.mps.synchronize()
                        t=perf_counter()
                        out=fn(*args) if j else native()
                        torch.mps.synchronize()
                        (ms[j] if i else first).append((perf_counter()-t)*1000)
                        assert out.is_mps and out.dtype==torch.float32 and out.shape==ref.shape
                        if i in (0,8):
                            result=out.cpu().numpy()
                            if j:
                                np.testing.assert_array_equal(result,ref)
                            else:
                                np.testing.assert_allclose(result,ref,rtol=3e-6,atol=3e-5)
                                err=max(err,float(np.max(np.abs(result-ref))))
                rows.append(dict(name=name,n=n,groups=len(ref),tree_exact=True,native_max_abs=err,
                                 first_ms=first,ms=ms,median_ms=list(map(median,ms))))
        return dict(mode=mode,device='mps',fallback='0',rows=rows,load_ms=setup,calls=dict(active.counts))


if __name__=='__main__':
    mode=sys.argv[1]
    result=run(mode)
    print(mode,len(result['rows']),result['calls'])
    (OUT/(mode+'.json')).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
