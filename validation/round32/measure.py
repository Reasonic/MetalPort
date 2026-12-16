"""Exercise both constexpr branches of two pinned upstream vector kernels."""
import importlib
import sys
import json
from pathlib import Path
import os
from time import perf_counter
import torch
import metalport
from metalport.runtime import Unsupported

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'validation/round22'))
import operators as src

DEST=ROOT/'.cache/round32/kernels'
OUT=ROOT/'outputs/round32'


def run(mode):
    src.DEST=DEST
    src.extract()
    sys.path.insert(0,str(DEST))
    old=mode=='before'
    assert Path(metalport.__file__).resolve().parent==(ROOT/'.cache/round32/before' if old else ROOT)/'metalport'
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    gen=torch.Generator().manual_seed(108)
    rows=[]
    with metalport.enable('mps',root=DEST,placement='source' if old else mode) as active:
        for file,name in src.CASES.items():
            fn=getattr(importlib.import_module(name),name)
            for dtype in ((torch.float32,) if old else (torch.float32,torch.float16,torch.bfloat16)):
                for n in ((31,) if old else (1,1023,1024,1025,98304)):
                    data=torch.randn(3,n,generator=gen,dtype=dtype)
                    ref=src.reference(*data,file=='swiglu.py')
                    inputs=data.to('mps')
                    bufs=[torch.full((n+2,),-33.,dtype=dtype,device='mps') for _ in range(3)]
                    xs=[t[1:-1] for t in bufs]
                    times=[[],[]]
                    err=[]
                    try:
                        for step in range(7):
                            pair=[]
                            for flag in ((1,) if old else (step%2,1-step%2)):
                                for x,t in zip(xs,inputs):
                                    x.copy_(t)
                                torch.mps.synchronize()
                                start=perf_counter()
                                fn[((n+1023)//1024,)](*xs,n,BLOCK_SIZE=1024,LONG_INDEXING=flag)
                                torch.mps.synchronize()
                                if step:
                                    times[flag].append(1000*(perf_counter()-start))
                                pair.append(torch.stack(xs).cpu())
                            assert torch.equal(*pair)
                        for y,t,b in zip(xs,ref,bufs):
                            assert y.is_mps and b[[0,-1]].eq(-33.).all()
                            tol={torch.float32:4e-6,torch.float16:.004,torch.bfloat16:.04}[dtype]
                            torch.testing.assert_close(y.cpu(),t,atol=tol,rtol=tol)
                            err.append(float((y.cpu().float()-t.float()).abs().max()))
                        rows.append(dict(kernel=name,n=n,dtype=str(dtype),ms=times,max_abs=err,equal=True))
                    except Unsupported as exc:
                        if not old:
                            raise
                        rows.append(dict(kernel=name,error=str(exc)))
        return dict(device='mps',fallback='0',calls=dict(active.counts),rows=rows)


if __name__=='__main__':
    mode=sys.argv[1]
    report=run(mode)
    (OUT/(mode+'.json')).write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(mode,len(report['rows']),report['calls'])
