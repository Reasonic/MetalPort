"""Compare conditional updates using inline extensions, CuPy and MPS."""
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import numpy as np
from fixtures import DECL,SWISH,GATE,HOST

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round108'
BASE=ROOT/'.cache/round108'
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
    (DIR/'raw108.py').write_text('import cupy as cp\n'+CALLER+
        f'swish=cp.RawKernel({SWISH!r},"act")\ngate=cp.RawKernel({GATE!r},"act")\n')


def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    callers()
    if mode in ('mpsify','TorchDevice'):
        from validation.round41.segment import competitor
        competitor(mode)
        missing=[]
        for key in ('raw108',):
            try:
                __import__(key)
            except ModuleNotFoundError as exc:
                missing.append(exc.name)
        assert missing==['cupy']
        return dict(missing=missing)

    import metalport
    from metalport.cuda_binding import resolve
    from metalport.cuda_subset import lower
    from metalport.runtime import Unsupported
    if mode=='before':
        assert Path(metalport.__file__).resolve().parent==BASE/'before/metalport'
        for src in (GATE,SWISH):
            assert lower(src,'act') is None
            try:
                resolve(DECL,src+HOST,['activate'],{})
            except Unsupported:
                continue
            raise AssertionError('unexpected prior acceptance')
        return dict(rejected=2)
    import torch
    sync=torch.mps.synchronize
    rows=[]
    with metalport.enable('mps',root=DIR,placement=mode) as ctx:
        t=perf_counter()
        import raw108
        funcs=[raw108.checked(DECL,src+HOST,'activate').activate for src in (GATE,SWISH)]
        sync()
        setup=perf_counter()-t
        for tag,host in inputs():
            a=host.reshape(-1)
            if tag=='synthetic':
                a=a*4
            n=a.size
            x=torch.from_numpy(np.pad(a,(3,1))).to('mps')[3:-1]
            buf=torch.full((n+6,),-55.,device='mps')
            out=buf[3:-3]
            grid=((n+127)//128,)
            args=(raw108.cp.ndarray(x),raw108.cp.ndarray(out),np.int32(n))
            for kind,fn,raw,native in zip(('gate','swish'),funcs,(raw108.gate,raw108.swish),
                                         (torch.nn.functional.hardsigmoid,torch.nn.functional.hardswish)):
                z=np.clip(a.astype(np.float64)+3,0,6)
                gold=(z if kind=='gate' else z*a)/6
                samples=[[],[],[]]
                worst=[0.,0.,0.]
                for step in range(9):
                    for j in range(3):
                        k=(j+step)%3
                        if k==2:
                            out.fill_(float('nan'))
                        sync()
                        t=perf_counter()
                        if k==0:
                            y=native(x)
                        elif k==1:
                            y=fn(x)
                        else:
                            raw(grid,(128,),args)
                            y=out
                        sync()
                        samples[k].append(1000*(perf_counter()-t))
                        assert y.is_mps and y.dtype==torch.float32
                        answer=y.cpu().numpy()
                        np.testing.assert_allclose(answer,gold,atol=1e-7,rtol=3e-7)
                        worst[k]=max(worst[k],float(np.max(np.abs(answer-gold))))
                        if k==1:
                            inline=answer.copy()
                    np.testing.assert_array_equal(inline,out.cpu().numpy())
                np.testing.assert_array_equal(x.cpu().numpy(),a)
                assert (buf[:3]==-55.).all() and (buf[-3:]==-55.).all()
                rows.append(dict(tag=tag,n=n,kind=kind,exact_pair=True,max_abs=worst,
                                 first=[v.pop(0) for v in samples],warm=samples,median=list(map(median,samples))))
        return dict(mode=mode,device='mps',fallback='0',setup_s=setup,rows=rows,calls=dict(ctx.counts),
                    source_sha256=hashlib.sha256((SWISH+GATE+HOST+DECL).encode()).hexdigest())


if __name__=='__main__':
    mode=sys.argv[1]
    result=run(mode)
    print(mode,result.get('calls',result))
    (OUT/f'{mode}.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
