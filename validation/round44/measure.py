"""CUDA source tests on two unmodified loader paths. Synchronize outside patched calls."""
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
import numpy as np
from fixtures import REVERSE,GATE,EDGE,CPP,CU

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'outputs/round44'
BASE=ROOT/'.cache/round44'
DIR=BASE/'sample'


def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    DIR.mkdir(exist_ok=True)
    kernels=dict(reflect=REVERSE,gate=GATE,edge=EDGE)
    for name,source in kernels.items():
        (DIR/(name+'.py')).write_text(f'import cupy as cp\nfn=cp.RawKernel({source!r},{name!r})\n')
    (DIR/'binding.py').write_text('from torch.utils.cpp_extension import load_inline\n'
        'def build(cpp,cu):\n    return load_inline("edges",cpp,cu,functions="contrast").contrast\n')
    sys.path.insert(0,str(DIR))
    if mode in ('mpsify','TorchDevice'):
        sys.path.insert(1,str(ROOT/'validation/round41'))
        from segment import competitor
        competitor(mode)
        try:
            import reflect
        except ModuleNotFoundError as exc:
            assert exc.name=='cupy'
            return dict(missing=exc.name,stage='import')
        raise AssertionError()
    import metalport
    import torch
    from metalport.compat import prepare
    from metalport.runtime import Unsupported
    old=mode=='before'
    assert Path(metalport.__file__).resolve().parent==(BASE/'before' if old else ROOT)/'metalport'
    review={k:prepare(DIR/(k+'.py'))['review_count'] for k in kernels}
    with metalport.enable('mps',placement='source' if old else mode,root=DIR) as active:
        import binding
        try:
            extension=binding.build(CPP,CU)
        except Unsupported as exc:
            assert old and min(review.values())>0
            return dict(review=review,wrapper=str(exc))
        assert not old and not any(review.values())
        rows=[]
        sync=torch.mps.synchronize
        gen=np.random.default_rng(108)
        for name in (*kernels,'extension'):
            module=__import__(name if name!='extension' else 'edge')
            cp=module.cp
            for n in (1,63,64,65,4097,1048587):
                a=gen.standard_normal(n,dtype=np.float32)
                x=cp.asarray(a)
                u=x._value
                dest=cp.empty_like(x)
                extra=(-n)%64
                if name=='reflect':
                    ref=np.pad(a,(0,extra),constant_values=-.25).reshape(-1,64)[:,::-1].flatten()[:n]
                    def native():
                        v=torch.cat((u,u.new_full((extra,),-.25)))
                        return v.view(-1,64).flip(1).flatten()[:n]
                elif name=='gate':
                    z=a-.125
                    ref=np.where(z>0,z,z*.2)+.25*a
                    def native():
                        v=u-.125
                        return torch.where(v>0,v,v*.2)+.25*u
                else:
                    v=np.pad(a*a,(0,extra)).reshape(-1,64)
                    ref=np.abs(np.roll(v,-1,axis=1)-v).flatten()[:n]
                    def native():
                        t=torch.cat((u*u,u.new_zeros(extra))).view(-1,64)
                        return (t.roll(-1,1)-t).abs().flatten()[:n]
                samples=[[],[]]
                first=[]
                errors=[]
                for i in range(9):
                    for j in (i%2,1-i%2):
                        sync()
                        start=perf_counter()
                        if not j:
                            y=native()
                        elif name=='extension':
                            y=extension(u)
                        else:
                            module.fn(((n+63)//64,),(64,),(x,dest,np.int32(n)))
                            y=dest._value
                        sync()
                        ms=1000*(perf_counter()-start)
                        if i:
                            samples[j].append(ms)
                        else:
                            first.append(ms)
                        assert y.is_mps and y.dtype==torch.float32
                        if i in (0,8):
                            actual=y.cpu().numpy()
                            if not np.allclose(actual,ref,atol=2e-6,rtol=2e-6):
                                print(name,n,i,j,actual[:3],ref[:3],flush=True)
                            np.testing.assert_allclose(actual,ref,atol=2e-6,rtol=2e-6)
                            if j:
                                errors.append(float(np.abs(actual-ref).max()))
                rows.append(dict(name=name,n=n,max_abs=max(errors),ms=samples,
                                 median_ms=list(map(median,samples)),first_ms=first))
        return dict(mode=mode,device='mps',fallback='0',torch=torch.__version__,rows=rows,calls=dict(active.counts))


if __name__=='__main__':
    key=sys.argv[1]
    result=run(key)
    print(key,result.get('calls',result.get('review',result.get('missing'))))
    (OUT/(key+'.json')).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
