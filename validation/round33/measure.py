"""Measure synthetic inline and file bindings through the real PyTorch loader imports."""
from pathlib import Path
import json
import sys
import os
from statistics import median
from time import perf_counter
import torch
import metalport
from metalport.runtime import Unsupported
from fixtures import CPP,CU,FILES,ONE,UNARY,CALLER

ROOT=Path(__file__).resolve().parents[2]
B=ROOT/'.cache/round33'
OUT=ROOT/'outputs/round33'


def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    old=mode=='before'
    assert Path(metalport.__file__).resolve().parent==(B/'before' if old else ROOT)/'metalport'
    base=B/'example'
    base.mkdir(exist_ok=True)
    paths=[base/'binding.cpp',base/'op.cu']
    for f,s in zip([*paths,base/'entry.py'],[FILES,CU,CALLER]):
        f.write_text(s)
    sys.path.insert(0,str(base))
    rows=[]
    gen=torch.Generator().manual_seed(108)
    with metalport.enable('mps',root=base,placement='source' if old else mode) as active:
        import entry
        for k,load in [('blend',lambda:entry.checked(CPP,CU,'blend').blend),
                       ('combine',lambda:entry.files(paths).combine),
                       ('square',lambda:entry.checked(ONE,UNARY,'square').square)]:
            try:
                fn=load()
            except Unsupported as e:
                if not old:
                    raise
                rows.append(dict(op=k,error=str(e)))
                continue
            for n in (1,65,4096,1048583):
                a,b=torch.randn(2,n,generator=gen)
                ref=b+.25*(a-b) if k!='square' else a*a-1.5
                x,y=a.to('mps'),b.to('mps')
                def native():
                    return y+.25*(x-y) if k!='square' else x*x-1.5
                def compiled():
                    return fn(x,y) if k!='square' else fn(x)
                ms=[[],[]]
                for r in range(9):
                    for j in (r%2,1-r%2):
                        torch.mps.synchronize()
                        start=perf_counter()
                        out=(native,compiled)[j]()
                        torch.mps.synchronize()
                        elapsed=(perf_counter()-start)*1000
                        if r:
                            ms[j].append(elapsed)
                        if j:
                            assert out.is_mps and out.dtype==torch.float32
                            torch.testing.assert_close(out.cpu(),ref,atol=2e-6,rtol=2e-6)
                            err=float((out.cpu()-ref).abs().max())
                rows.append(dict(op=k,n=n,ms=ms,median_ms=list(map(median,ms)),max_abs=err))
        return dict(device='mps',fallback='0',calls=dict(active.counts),rows=rows)


if __name__=='__main__':
    mode=sys.argv[1]
    report=run(mode)
    print(mode,report['calls'],len(report['rows']))
    (OUT/(mode+'.json')).write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
