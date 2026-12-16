"""Import the complete upstream source file with its original launch and host code."""
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import torch
import metalport
from metalport.compat import prepare
from metalport.runtime import Unsupported

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round101'
SRC=ROOT/'.cache/round48/liger/src/liger_kernel/ops/llama4_rope.py'
sys.path.insert(0,str(SRC.parent))


def reference(x,f,sign):
    z=torch.view_as_complex(x.double().unflatten(-1,(-1,2)))
    phase=torch.view_as_complex(f.double())[:,None,:]
    return torch.view_as_real(z*(phase if sign==1. else phase.conj())).flatten(-2)


def native(x,f,sign):
    a,b=x[...,::2].float(),x[...,1::2].float()
    c,d=f[:,None,:,0],f[:,None,:,1]*sign
    return torch.stack([a*c-b*d,a*d+b*c],dim=-1).flatten(-2).to(x.dtype)


def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    digest=hashlib.sha256(SRC.read_bytes()).hexdigest()
    assert digest=='263576853c98d5f164faba2bb22a45f69721ee2102a9338f677a548fab1ced5b'
    review=prepare(SRC)['review_count']
    if mode=='before':
        assert review
        return dict(review=review)
    assert not review
    if mode in ('mpsify','TorchDevice'):
        from validation.round41.segment import competitor
        competitor(mode)
        try:
            import llama4_rope
        except ModuleNotFoundError as e:
            assert e.name=='triton'
            return dict(missing=e.name)
        raise AssertionError('matched execution needed')
    sync=torch.mps.synchronize
    rows=[]
    gen=torch.Generator().manual_seed(101)
    with metalport.enable('mps',root=SRC.parent,placement=mode) as ctx:
        t=perf_counter()
        import llama4_rope as api
        assert Path(api.__file__).resolve()==SRC.resolve()
        setup=perf_counter()-t
        for i,(b,n,h,g,d) in enumerate([(1,1,1,1,6),(2,9,3,6,46),(1,19,14,2,64),
                                       (3,31,8,2,130),(1,129,12,3,192),(1,12,4,2,514),(1,513,32,8,128)]):
            offset=5 if i%2 else 0
            for dtype in (torch.float32,torch.float16,torch.bfloat16):
                src=[torch.randn((b,n,heads,d),generator=gen).to(dtype) for heads in (h,g)]
                angle=torch.randn((n,d//2),generator=gen)
                cpu=torch.stack((angle.cos(),angle.sin()),-1)
                dev=[x.to('mps') for x in src]
                table=cpu.to('mps')
                arg=torch.view_as_complex(table) if i in (2,4) else table
                backing=[torch.full((x.numel()+2*offset,),-18.,device='mps',dtype=dtype) for x in src]
                buffers=[s[offset:offset+x.numel()].view_as(x) for x,s in zip(src,backing)]
                for sign in (1.,-1.):
                    gold=[reference(x,cpu,sign) for x in src]
                    samples=[[],[]]
                    for step in range(6):
                        for j in (step%2,1-step%2):
                            for x,y in zip(buffers,dev):
                                x.copy_(y)
                            sync()
                            t=perf_counter()
                            if j:
                                if sign==1. and i%2==0:
                                    result=api.LigerLlama4RopeFunction.apply(*buffers,arg)
                                else:
                                    result=api.llama4_rope_forward(*buffers,arg,16 if offset else None,sign)
                            else:
                                result=tuple(native(x,table,sign) for x in buffers)
                            sync()
                            samples[j].append(1000*(perf_counter()-t))
                            assert all(y.is_mps and y.dtype==dtype for y in result)
                            if j:
                                assert all(y.data_ptr()==x.data_ptr() for y,x in zip(result,buffers))
                            if step in (0,5):
                                error=max(float((y.cpu().double()-ref).norm()/ref.norm()) for y,ref in zip(result,gold))
                                assert error<{torch.float32:2e-6,torch.float16:.0005,torch.bfloat16:.004}[dtype],error
                                if j:
                                    rel=error
                                if offset:
                                    assert all((s[:offset]==-18.).all() and (s[-offset:]==-18.).all() for s in backing)
                    assert torch.equal(table.cpu(),cpu)
                    rows.append(dict(shape=[b,n,h,g,d],dtype=str(dtype),offset=offset,sign=sign,
                                     complex=arg.is_complex(),l2=rel,first=[v.pop(0) for v in samples],
                                     warm=samples,median=list(map(median,samples))))
        x=torch.ones((1,5,2,32),device='mps')
        y=x.clone()
        table=torch.ones((5,16,2),device='mps')
        denied=0
        for args in ((x,x,table),(x,y,table[:4]),(x,y,table.half()),(x,y,table,7),
                     (x,y,table,None,float('nan')),(x,y[:,:,:1,:12],table)):
            try:
                api.llama4_rope_forward(*args)
            except Unsupported:
                assert (x==1).all() and (y==1).all()
                denied+=1
            else:
                raise AssertionError('unsafe launch')
        assert hashlib.sha256(SRC.read_bytes()).hexdigest()==digest
        print(mode,len(rows),dict(ctx.counts),flush=True)
        return dict(mode=mode,sha256=digest,setup=setup,device='mps',fallback='0',rows=rows,
                    calls=dict(ctx.counts),rejected=denied)


if __name__=='__main__':
    mode=sys.argv[1]
    (OUT/f'{mode}.json').write_text(json.dumps(run(mode),indent=2,allow_nan=False)+'\n')
