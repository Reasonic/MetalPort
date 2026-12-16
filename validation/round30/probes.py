"""Reproduce previous behavior and measure direct calls against native MPS."""
import json
import os
import sys
import tempfile
from statistics import median
from time import perf_counter
from pathlib import Path
import torch
import metalport
from metalport.compat import transform

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tests'))
from test_eager_choice import CASE
from test_grid_adjoint import SCRIPT


def run(mode,previous):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    path=ROOT/'.cache/round30/before' if previous else ROOT
    assert Path(metalport.__file__).resolve().parent==path/'metalport'
    with tempfile.TemporaryDirectory() as tmp:
        p=Path(tmp)/'model.py'
        p.write_text(CASE+SCRIPT)
        module={}
        exec(transform(p,placement=mode)[0],module)
        with metalport.enable('mps',root=tmp,placement=mode) as active:
            gen=torch.Generator().manual_seed(108)
            x=torch.randn(2,8,47,64,generator=gen)
            grid=torch.rand(2,35,50,2,generator=gen)*3-1.5
            grad=torch.randn(2,8,35,50,generator=gen)
            args=[a.to('mps') for a in (grad,x,grid)]
            state=torch.zeros_like(args[1])
            def step(x,state):
                return state.add_(x)
            def measure(fn,ref):
                actual=fn()
                err=[]
                for t,r in zip(actual,ref):
                    assert t.is_mps and t.isfinite().all()
                    torch.testing.assert_close(t.cpu(),r,atol=1e-4,rtol=2e-5)
                    err.append((t.cpu()-r).abs().max().item())
                times=[]
                for _ in range(7):
                    torch.mps.synchronize()
                    start=perf_counter()
                    for _ in range(20):
                        fn()
                    torch.mps.synchronize()
                    times.append((perf_counter()-start)*50)
                return dict(ms=times,median_ms=median(times),max_abs=err)
            result={}
            for name in ('graph','eager','bilinear','nearest'):
                try:
                    if name in ('graph','eager'):
                        state.zero_()
                        result[name]=measure(lambda:[module['choose'](name=='graph',step,args[1],state)],[x])
                    else:
                        opt=(int(name=='nearest'),1,False,[True,True])
                        ref=torch.ops.aten.grid_sampler_2d_backward(grad,x,grid,*opt)
                        result[name]=measure(lambda:module['backward'](*args,*opt),ref)
                except (RuntimeError,NotImplementedError,AssertionError,TypeError) as e:
                    if not previous:
                        raise
                    result[name]=dict(error=type(e).__name__,detail=str(e).splitlines()[0][:120])
            result['calls']=dict(active.counts)
            print(mode,{k:v.get('median_ms',v.get('detail')) for k,v in result.items()})
            tag='before' if previous else 'after'
            (ROOT/f'outputs/round30/{tag}-{mode}.json').write_text(json.dumps(result,indent=2)+'\n')


if __name__=='__main__':
    run(sys.argv[1],sys.argv[2]=='before')
