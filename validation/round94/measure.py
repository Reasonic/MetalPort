"""Exercise CUDA event callers on the single exposed queue, inside a watchdog."""
from pathlib import Path
import os
import sys
import json
from time import perf_counter
from statistics import median

import weakref
import torch
import metalport
from metalport.runtime import Unsupported

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round94'
SRC=ROOT/'validation/round94'


def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    sys.path.insert(0,str(SRC))
    if mode=='before':
        assert Path(metalport.__file__).resolve().parent==ROOT/'.cache/round94/before/metalport'
    with metalport.enable('mps',root=SRC,placement='source' if mode=='before' else mode) as ctx:
        import backend
        if mode=='before':
            a,b=backend.make_event(True),backend.make_event(True)
            x=torch.ones(1024,1024,device='mps')
            a.record()
            y=x@x
            b.record()
            b.synchronize()
            assert a.elapsed_time(b)>0
            try:
                a.record()
            except Unsupported:
                return dict(rejected=True)
            raise AssertionError('unexpected timing availability')
        x=torch.ones((1024,1024),device='mps')
        w=x.t().contiguous()
        sync=torch.mps.synchronize
        y=x@w
        sync()
        rows=[]
        a0,b0=backend.make_event(True),backend.make_event(True)
        buffers=[]
        pinned=str(torch.__version__).startswith('2.14.')
        for i in range(12):
            src=torch.arange(1024*257,dtype=torch.float32)+i
            dst=torch.empty_like(src)
            if pinned:
                src,dst=backend.pin(src),backend.pin(dst)
                assert src.is_pinned() and dst.is_pinned()
            fence,temp=backend.roundtrip(src,dst)
            assert temp.is_mps
            ref=weakref.ref(temp.untyped_storage())
            del temp
            assert ref() is not None
            fence.synchronize()
            assert ref() is None and fence.query() and torch.equal(src,dst)
            buffers.append(True)
        for count in (1,8,32):
            pairs=[]
            for i in range(8):
                pair=[]
                for j in (i%2,1-i%2):
                    make=(lambda:backend.make_event(True)) if j else (lambda:torch.mps.Event(enable_timing=True))
                    a,b=(a0,b0) if j else (make(),make())
                    sync()
                    start=perf_counter()
                    a.record()
                    for _ in range(count):
                        y=x@w
                    b.record()
                    if j and i%2:
                        b.synchronize()
                    else:
                        sync()
                    wall=1000*(perf_counter()-start)
                    assert a.query() and b.query() and y.is_mps
                    elapsed=a.elapsed_time(b)
                    assert 0<elapsed<=wall*1.05 and y[0,0].item()==1024
                    if j:
                        assert all(a.elapsed_time(b)==elapsed for _ in range(5))
                    pair.append((j,elapsed,wall))
                    del a,b
                pairs.append([t[1:] for t in sorted(pair)])
            rows.append(dict(count=count,first=pairs[0],warm=pairs[1:],
                             median=[[median(p[j][k] for p in pairs[1:]) for k in range(2)] for j in range(2)]))
        return dict(buffers=len(buffers),pinned=pinned,rows=rows,calls=dict(ctx.counts),mode=mode,torch=str(torch.__version__),device='mps',fallback='0')


if __name__=='__main__':
    name=sys.argv[1]
    rec=run(name.split('-')[-1])
    print(name,rec.get('calls',rec))
    (OUT/(name+'.json')).write_text(json.dumps(rec,indent=2,allow_nan=False)+'\n')
