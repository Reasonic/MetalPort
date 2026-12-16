"""Verify actual CPU pinning and ordered nonblocking round trips."""
import sys
import os
import json
from statistics import median
from pathlib import Path
from time import perf_counter

import torch
import metalport
from metalport.runtime import Unsupported

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round77'
SRC=ROOT/'validation/round77'


def run(name):
    mode=name.split('-')[-1]
    if mode=='before':
        assert Path(metalport.__file__).resolve().parent==ROOT/'.cache/round77/before/metalport'
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    with metalport.enable('mps',root=SRC,placement='source' if mode=='before' else mode) as ctx:
        import backend
        x=torch.arange(32,dtype=torch.float32)
        if mode=='before' or name.startswith('legacy'):
            outcomes=[]
            for f in (backend.allocate,backend.pin):
                try:
                    t=f(x)
                    outcomes.append([t.device.type,t.is_pinned()])
                except Unsupported:
                    outcomes.append('unsupported')
                except RuntimeError:
                    outcomes.append('runtime_error')
            if mode!='before':
                assert outcomes==['unsupported']*2
            return dict(mode=mode,torch=str(torch.__version__),outcomes=outcomes)
        rows=[]
        for dtype in (torch.float32,torch.float16,torch.bfloat16):
            for shape in ((8,896),(512,4096)):
                x=torch.randn(shape,dtype=dtype,generator=torch.Generator().manual_seed(755))
                src=backend.pin(x)
                dst=backend.allocate(x)
                assert src.is_pinned() and dst.is_pinned() and src.device.type==dst.device.type=='cpu'
                assert backend.pinned(src) and not backend.pinned(x) and torch.equal(x,src)
                samples=[[],[]]
                for i in range(8):
                    for j in (i%2,1-i%2):
                        dst.fill_(float('nan'))
                        torch.mps.synchronize()
                        start=perf_counter()
                        if j:
                            y=backend.transfer(src,dst)
                        else:
                            y=src.to('mps',non_blocking=True)
                            dst.copy_(y,non_blocking=True)
                        torch.mps.synchronize()
                        samples[j].append(1000*(perf_counter()-start))
                        assert y.is_mps and y.dtype==dtype and torch.equal(dst,x)
                rows.append(dict(dtype=str(dtype),shape=shape,exact=True,pinned=True,
                                 first_ms=[s[0] for s in samples],warm_ms=[s[1:] for s in samples],
                                 median_ms=[median(s[1:]) for s in samples]))
        return dict(mode=mode,torch=str(torch.__version__),device='mps',fallback='0',rows=rows,calls=dict(ctx.counts))


if __name__=='__main__':
    name=sys.argv[1]
    result=run(name)
    print(name,result.get('calls',result))
    (OUT/(name+'.json')).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
