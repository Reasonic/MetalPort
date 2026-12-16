"""Run the same literal CuPy launches in isolated import environments."""
from pathlib import Path
import os
import json
from statistics import median
import sys
from time import perf_counter
import numpy as np
from fixtures import POINT,REVERSE,NEIGHBOR

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'.cache/round31'
DIR=BASE/'programs'
OUT=ROOT/'outputs/round31'


def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    DIR.mkdir(exist_ok=True)
    files={'combine':POINT,'reverse':REVERSE,'neighbor':NEIGHBOR}
    for name,code in files.items():
        (DIR/(name+'.py')).write_text(f'import cupy as cp\nfn=cp.RawKernel({code!r},{name!r})\n')
    sys.path.insert(0,str(DIR))
    if mode in ('mpsify','TorchDevice'):
        pkg=__import__(mode)
        assert Path(pkg.__file__).resolve().is_relative_to(ROOT/'.cache/compare'/mode)
        try:
            __import__('combine')
        except ModuleNotFoundError as e:
            assert e.name=='cupy'
            return dict(stage='import',error=str(e),fallback='0')
        raise AssertionError('Check competitor execution before reporting')
    import metalport
    from metalport.compat import prepare
    assert Path(metalport.__file__).resolve().parent==(BASE/'before' if mode=='before' else ROOT)/'metalport'
    checks={k:prepare(DIR/(k+'.py'))['review_count'] for k in files}
    if mode=='before':
        assert min(checks.values())>0
        return checks
    assert max(checks.values())==0
    import torch
    import pycparser
    rows=[]
    gen=np.random.default_rng(108)
    with metalport.enable('mps',placement=mode,root=DIR) as active:
        for name,block in [('combine',128),('reverse',64),('neighbor',128)]:
            module=__import__(name)
            cp=module.cp
            for n in ([1,4097,1048587] if name=='combine' else [block,4096,1048576]):
                a,b=gen.standard_normal((2,n),dtype=np.float32)
                x,y=cp.asarray(a),cp.asarray(b)
                out=cp.empty_like(x)
                u,v=x._value,y._value
                size=((n+block-1)//block,)
                if name=='combine':
                    args=(x,np.float32(-.75),y,out,np.int32(n))
                    ref=(a-b)*(-.75)+.125*a*b
                    def native():
                        return (u-v)*(-.75)+.125*u*v
                elif name=='reverse':
                    args=(x,out)
                    ref=-a.reshape(-1,64)[:,::-1].flatten()
                    def native():
                        return -u.view(-1,64).flip(1).flatten()
                else:
                    args=(out,x,y)
                    z=(a*b).reshape(-1,128)
                    ref=(np.roll(z,-1,axis=1)-z).flatten()
                    def native():
                        t=(u*v).view(-1,128)
                        return (t.roll(-1,1)-t).flatten()
                ms=[[],[]]
                first=[]
                for i in range(9):
                    for j in (i%2,1-i%2):
                        torch.mps.synchronize()
                        start=perf_counter()
                        if j:
                            module.fn(size,(block,),args)
                            result=out._value
                        else:
                            result=native()
                        torch.mps.synchronize()
                        elapsed=(perf_counter()-start)*1000
                        if i:
                            ms[j].append(elapsed)
                        else:
                            first.append(elapsed)
                        if i in (0,8):
                            assert result.is_mps
                            np.testing.assert_allclose(result.cpu().numpy(),ref,rtol=2e-6,atol=2e-6)
                err=float(np.abs(out.get()-ref).max())
                rows.append(dict(kernel=name,n=n,max_abs=err,ms=ms,median_ms=list(map(median,ms)),first_ms=first))
                print(mode,name,n,err,rows[-1]['median_ms'],flush=True)
        assert active.counts['cuda_subset/metal']==81
        return dict(device='mps',fallback='0',calls=dict(active.counts),rows=rows,pycparser=pycparser.__version__)


if __name__=='__main__':
    mode=sys.argv[1]
    report=run(mode)
    (OUT/(mode+'.json')).write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
