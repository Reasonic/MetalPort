"""Compare guarded exits using inline extensions, CuPy, Triton and MPS."""
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import numpy as np
from fixtures import DECL,CUDA,HOST,TRITON

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round106'
BASE=ROOT/'.cache/round106'
DIR=BASE/'src'
sys.path.insert(0,str(DIR))
sys.path.append(str(ROOT))
from validation.round33.fixtures import CALLER


def inputs():
    paths=[('wan','round82/384x640x17x20-5-5-source.npy'),
           ('hunyuan','round89/224x384x17x20-89-source.npy')]
    for tag,path in paths:
        file=OUT.parent/path
        assert hashlib.sha256(file.read_bytes()).hexdigest()==json.loads(file.with_suffix('.json').read_bytes())['sha256']
        a=np.load(file,allow_pickle=False).astype(np.float32)
        yield tag,a.reshape(-1,a.shape[-1])
    for h,w in ((1,1),(7,17),(8,16),(9,17),(23,177),(1023,1025)):
        yield 'synthetic',((np.arange(h*w,dtype=np.float32)%31-15)*.125).reshape(h,w)


def callers():
    DIR.mkdir(exist_ok=True,parents=True)
    (DIR/'vector106.py').write_text(TRITON)
    (DIR/'raw106.py').write_text('import cupy as cp\n'+CALLER+f'clip=cp.RawKernel({CUDA!r},"clip")\n')


def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    callers()
    if mode in ('mpsify','TorchDevice'):
        from validation.round41.segment import competitor
        competitor(mode)
        missing=[]
        for key in ('raw106','vector106'):
            try:
                __import__(key)
            except ModuleNotFoundError as exc:
                missing.append(exc.name)
        assert missing==['cupy','triton']
        return dict(missing=missing)

    import metalport
    from metalport.compat import prepare
    from metalport.cuda_binding import resolve
    from metalport.cuda_subset import lower
    from metalport.runtime import Unsupported
    review=prepare(DIR/'vector106.py')['review_count']
    if mode=='before':
        assert Path(metalport.__file__).resolve().parent==BASE/'before/metalport'
        assert review and lower(CUDA,'clip') is None
        try:
            resolve(DECL,CUDA+HOST,['cap'],{})
        except Unsupported:
            return dict(review=review,cuda_rejected=True)
        raise AssertionError('unexpected prior acceptance')
    assert not review and lower(CUDA,'clip')
    import torch
    sync=torch.mps.synchronize
    rows=[]
    with metalport.enable('mps',root=DIR,placement=mode) as ctx:
        t=perf_counter()
        import vector106,raw106
        fn=raw106.checked(DECL,CUDA+HOST,'cap').cap
        sync()
        setup=perf_counter()-t
        for tag,host in inputs():
            a=host.reshape(-1)
            if tag=='synthetic':
                a=a*4
            n=a.size
            gold=np.clip(a,0,6)
            x=torch.from_numpy(np.pad(a,(3,1))).to('mps')[3:-1]
            buf=torch.full((n+6,),-55.,device='mps')
            out=buf[3:-3]
            grid=((n+127)//128,)
            args=(raw106.cp.ndarray(x),raw106.cp.ndarray(out),np.int32(n))
            samples=[[] for _ in range(4)]
            for step in range(9):
                for j in range(4):
                    k=(j+step)%4
                    out.fill_(float('nan'))
                    sync()
                    t=perf_counter()
                    if k==0:
                        y=x.clamp(0,6)
                    elif k==1:
                        y=fn(x)
                    elif k==2:
                        raw106.clip(grid,(128,),args)
                        y=out
                    else:
                        vector106.choose[grid](x,out,n,128,True)
                        y=out
                    sync()
                    samples[k].append(1000*(perf_counter()-t))
                    assert y.is_mps and y.dtype==torch.float32
                    np.testing.assert_array_equal(y.cpu().numpy(),gold)
            vector106.choose[grid](x,out,n,128,False)
            np.testing.assert_array_equal(out.cpu().numpy(),np.maximum(a,0))
            np.testing.assert_array_equal(x.cpu().numpy(),a)
            for flag in (2,-1,.5):
                try:
                    vector106.choose[grid](x,out,n,128,flag)
                except Unsupported:
                    continue
                raise AssertionError('unchecked constexpr')
            np.testing.assert_array_equal(out.cpu().numpy(),np.maximum(a,0))
            assert (buf[:3]==-55.).all() and (buf[-3:]==-55.).all()
            rows.append(dict(tag=tag,n=n,exact=True,first=[v.pop(0) for v in samples],
                             warm=samples,median=list(map(median,samples))))
        return dict(mode=mode,device='mps',fallback='0',setup_s=setup,rows=rows,calls=dict(ctx.counts),
                    source_sha256=hashlib.sha256((CUDA+HOST+DECL+TRITON).encode()).hexdigest())


if __name__=='__main__':
    mode=sys.argv[1]
    result=run(mode)
    print(mode,result.get('calls',result))
    (OUT/f'{mode}.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
