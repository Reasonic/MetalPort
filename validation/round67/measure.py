"""Exercise scoped default-queue lifetimes, measuring explicit event costs."""
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import torch
import metalport
from metalport.compat import prepare

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'.cache/round67'
OUT=ROOT/'outputs/round67'
DEST=BASE/'case'
CALLER="""import torch

def keep(x,queue):
    x.record_stream(queue)

def compute(x,w):
    queue=torch.cuda.current_stream()
    default=torch.cuda.default_stream()
    with torch.cuda.stream(queue):
        with torch.cuda.stream(None):
            y=x@w
        event=queue.record_event()
        x.record_stream(queue)
        default.wait_event(event)
        z=torch.nn.functional.silu(y)
        y.record_stream(queue)
    return z,event,queue
"""


def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    old=mode=='before'
    assert Path(metalport.__file__).resolve().parent==(BASE/'before' if old else ROOT)/'metalport'
    DEST.mkdir(exist_ok=True)
    path=DEST/'lifetime67.py'
    path.write_text(CALLER)
    review=prepare(path)['review_count']
    sys.path.insert(0,str(DEST))
    failures={}
    rows=[]
    with metalport.enable('mps',root=DEST,placement='source' if old else mode) as ctx:
        import lifetime67
        sync=torch.mps.synchronize
        if old:
            x=torch.ones((2,2),device='mps')
            for name,fn in [('stream',lambda:lifetime67.compute(x,x)),
                            ('lifetime',lambda:lifetime67.keep(x,ctx.default_queue()))]:
                try:
                    fn()
                except (RuntimeError,TypeError,AttributeError,ValueError) as exc:
                    failures[name]=type(exc).__name__
            assert review>0 and len(failures)==2,failures
            return dict(rejected=failures,review=review)
        assert review==0
        gen=torch.Generator().manual_seed(670)
        for width in (64,512,2048):
            a=torch.randn(64,width,generator=gen)/width**.5
            w=torch.randn(width,width,generator=gen)
            ref=torch.nn.functional.silu(a.double()@w.double())
            device_w=w.to('mps')
            samples=[[],[]]
            errors=[]
            pending=0
            for i in range(9):
                for j in (i%2,1-i%2):
                    x=a.to('mps')
                    sync()
                    t=perf_counter()
                    if j:
                        z,event,queue=lifetime67.compute(x,device_w)
                        assert event.query() in (True,False)
                        pending+=int(not event.query())
                    else:
                        z=torch.nn.functional.silu(x@device_w)
                    del x
                    # Reuse candidates are submitted before checking completion.
                    scratch=torch.full_like(z,-7.)
                    if j:
                        queue.synchronize()
                        assert event.query() and not queue._pending
                    else:
                        sync()
                    samples[j].append(1000*(perf_counter()-t))
                    if not j:
                        native=z.cpu()
                    assert z.is_mps and scratch.is_mps
                    if j and i%2==0:
                        assert torch.equal(z.cpu(),native)
                    rel=float((z.cpu().double()-ref).norm()/ref.norm())
                    assert rel<1e-4
                    errors.append(rel)
            rows.append(dict(width=width,relative_l2=max(errors),pending_observed=pending,
                             first_ms=[s[0] for s in samples],warm_ms=[s[1:] for s in samples],
                             median_ms=[median(s[1:]) for s in samples]))
        # Do not synchronize this last upload explicitly. Session exit must drain it.
        lifetime67.keep(device_w,queue)
    assert not queue._pending
    return dict(mode=mode,device='mps',fallback='0',calls=dict(ctx.counts),rows=rows,exit_drained=True)


if __name__=='__main__':
    mode=sys.argv[1]
    result=run(mode)
    print(mode,result.get('calls',result))
    (OUT/(mode+'.json')).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
