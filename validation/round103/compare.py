import hashlib
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import numpy as np
import torch
import metalport
from metalport.compat import prepare
from metalport.cuda_subset import lower
from metalport.cuda_binding import resolve
from metalport.runtime import Unsupported
sys.path.append(str(Path(__file__).resolve().parents[2]))
from validation.round33.fixtures import CALLER
from programs import programs,expressions,DECL,SEED

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round103'
WORK=ROOT/'.cache/round103/inputs'


def direct(a,b,spec):
    ops,alpha,beta=spec
    value=a*alpha-b*beta
    for op in ops:
        arg=value.abs()+.125 if op in ('log','sqrt') else value*.375
        value=getattr(torch,op)(arg)+a*.0625
    return value


def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    WORK.mkdir(parents=True,exist_ok=True)
    sys.path.insert(0,str(WORK))
    batches=[expressions(i,s) for i,s in enumerate(programs())]
    source='import triton\nimport triton.language as tl\n'+'\n'.join(t for _,_,t in batches)
    path=WORK/'jobs103.py'
    path.write_text(source)
    (WORK/'raw103.py').write_text('import cupy as cp\n'+CALLER+'\n'+'\n'.join(
        f'job{i}=cp.RawKernel({code!r},"job{i}")' for i,(code,_,t) in enumerate(batches)))
    review=prepare(path)['review_count']
    if mode=='before':
        assert review>0
        return dict(review=review)
    assert not review and any(row["action"].startswith("CuPy arrays") for row in prepare(WORK/"raw103.py")["findings"])
    if mode in ('mpsify','TorchDevice'):
        from validation.round41.segment import competitor
        competitor(mode)
        missing=[]
        for module in ('jobs103','raw103'):
            try:
                __import__(module)
            except ModuleNotFoundError as e:
                missing.append(e.name)
        assert missing==['triton','cupy']
        return dict(missing=missing)
    rejected=0
    for i,(code,inline,tir) in enumerate(batches):
        for old,new in [('a[i]','a[i+1]'),('i>=n','i>n')]:
            assert old in code and lower(code.replace(old,new,1),f'job{i}') is None
            rejected+=1
        try:
            resolve(DECL,inline.replace('(n+block-1)','(n+block-2)'),['blend'],{})
        except Unsupported:
            rejected+=1
        else:
            raise AssertionError('short grid')
        for old,new in [('a+o','a+o+1'),('live=o<n','live=o<=n')]:
            wrong=WORK/'bad103.py'
            wrong.write_text('import triton\nimport triton.language as tl\n'+tir.replace(old,new,1))
            assert prepare(wrong)['review_count']>0
            rejected+=1
    sync=torch.mps.synchronize
    rows=[]
    with metalport.enable('mps',root=WORK,placement=mode) as ctx:
        t=perf_counter()
        import jobs103,raw103
        modules=[raw103.checked(DECL,inline,'blend') for _,inline,_ in batches]
        setup=perf_counter()-t
        for i,spec in enumerate(programs()):
            _,alpha,beta=spec
            kernel=getattr(jobs103,f'job{i}')
            raw=getattr(raw103,f'job{i}')
            for n in ((1,127,128,129,257,511)[i%6],32771,262147):
                a=torch.linspace(-2.,2.,n)
                b=torch.roll(a,n//3)
                gold=direct(a.double(),b.double(),spec)
                x,z=a.to('mps'),b.to('mps')
                offset=i%2*5
                backing=torch.full((n+2*offset,),-77.,device='mps')
                y=backing[offset:offset+n]
                buffers=[raw103.cp.asarray(v,copy=False) for v in (x,z,y)]
                args=(np.int32(n),buffers[0],np.float32(beta),buffers[2],buffers[1],np.float32(alpha))
                grid=((n+127)//128,)
                samples=[[],[],[],[]]
                errors=[0.]*4
                for step in range(5):
                    for j in range(4):
                        k=(step+j)%4
                        y.fill_(float('nan'))
                        sync()
                        t=perf_counter()
                        if k==0:
                            result=direct(x,z,spec)
                        elif k==1:
                            kernel[grid](x,z,y,n,128)
                            result=y
                        elif k==2:
                            raw(grid,(128,),args)
                            result=y
                        else:
                            result=modules[i].blend(alpha,z,beta,x)
                        sync()
                        samples[k].append(1000*(perf_counter()-t))
                        assert result.is_mps and result.dtype==torch.float32
                        if step in (0,4):
                            value=result.cpu().double()
                            err=float((value-gold).abs().max())
                            assert err<3e-6,(i,n,k,err,spec)
                            errors[k]=max(errors[k],err)
                            if offset:
                                assert (backing[:offset]==-77.).all() and (backing[-offset:]==-77.).all()
                assert torch.equal(x.cpu(),a) and torch.equal(z.cpu(),b)
                rows.append(dict(index=i,n=n,spec=spec,offset=offset,errors=errors,
                                 first=[v.pop(0) for v in samples],warm=samples,median=list(map(median,samples))))
        print(mode,dict(ctx.counts),len(rows))
        return dict(mode=mode,device='mps',fallback='0',setup=setup,rejected=rejected,seed=SEED,
                    calls=dict(ctx.counts),rows=rows,sha256=hashlib.sha256(source.encode()).hexdigest())


if __name__=='__main__':
    mode=sys.argv[1]
    (OUT/f'{mode}.json').write_text(json.dumps(run(mode),indent=2,allow_nan=False)+'\n')
