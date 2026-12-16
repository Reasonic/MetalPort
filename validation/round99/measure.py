"""Hash-checked forward and explicit gradient kernels, outside package initialization."""
import ast
from hashlib import sha256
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
WORK=ROOT/'.cache/round99/sample'
SOURCE=ROOT/'.cache/round48/liger/src/liger_kernel/ops/geglu.py'


def extract():
    digest=sha256(SOURCE.read_bytes()).hexdigest()
    assert digest=='c868f150d58fe1ff2913872b500fd76764075f73f6ea655217bdc2e0a72fc097'
    src=SOURCE.read_text()
    parts=['import triton','import triton.language as tl','from triton.language.extra.libdevice import tanh']
    for fn in ast.parse(src).body:
        if isinstance(fn,ast.FunctionDef) and fn.name.endswith('_kernel'):
            parts.append(''.join(src.splitlines(True)[fn.decorator_list[0].lineno-1:fn.end_lineno]))
    assert len(parts)==5
    WORK.mkdir(parents=True,exist_ok=True)
    file=WORK/'rows99.py'
    file.write_text('\n'.join(parts))
    return digest,file


def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    digest,file=extract()
    sys.path.insert(0,str(WORK))
    review=prepare(file)['review_count']
    if mode=='before':
        assert review
        return dict(review=review)
    if mode in ('mpsify','TorchDevice'):
        from validation.round41.segment import competitor
        competitor(mode)
        try:
            import rows99
        except ModuleNotFoundError as e:
            assert e.name=='triton'
            return dict(missing=e.name)
        raise AssertionError('matched execution needed')
    assert not review
    sync=torch.mps.synchronize
    rows=[]
    gen=torch.Generator().manual_seed(701)
    with metalport.enable('mps',root=WORK,placement=mode) as ctx:
        start=perf_counter()
        import rows99
        setup=perf_counter()-start
        for dtype in [torch.float32,torch.float16,torch.bfloat16]:
            for m,n,p in [(1,7,0),(3,65,3),(19,767,0),(19,767,5),(64,3072,0),(128,8193,0)]:
                sh=(m,n)
                x,y,g=[(torch.randn(sh,generator=gen)*2).to(dtype) for _ in range(3)]
                with torch.inference_mode(False), torch.enable_grad():
                    a,b=[t.double().clone().requires_grad_() for t in (x,y)]
                    result=torch.nn.functional.gelu(a,approximate='tanh')*b
                    ga,gb=torch.autograd.grad(result,(a,b),g.double().clone())
                ref=(result.detach(),ga,gb)
                stores=[torch.full((m,n+p),23.,dtype=dtype,device='mps') for _ in range(4)]
                u,v,d,z=[s[:,p:] for s in stores]
                X,Y,G=[t.to('mps') for t in (x,y,g)]
                block=1<<(n-1).bit_length()
                fwd=rows99._geglu_tanh_forward_kernel[(m,)]
                bwd=rows99._geglu_tanh_backward_kernel[(m,)]
                args=dict(n_cols=n,BLOCK_SIZE=block,num_warps=4)
                def port():
                    fwd(u,v,z,n+p,**args)
                    bwd(d,u,v,n+p,**args)
                    return z,u,v
                def native():
                    h=torch.nn.functional.gelu(u.float(),approximate='tanh').to(dtype)
                    r=h*v
                    da=torch.ops.aten.gelu_backward.default((d*v).float(),u.float(),approximate='tanh')
                    return r,da.to(dtype),d*h
                times=[[],[]]
                errors=[]
                for i in range(6):
                    for j in (i%2,1-i%2):
                        u.copy_(X)
                        v.copy_(Y)
                        d.copy_(G)
                        z.fill_(float('nan'))
                        sync()
                        t=perf_counter()
                        actual=(native,port)[j]()
                        sync()
                        times[j].append(1000*(perf_counter()-t))
                        assert all(o.is_mps and o.dtype==dtype for o in actual)
                        if i in (0,5):
                            err=[float((o.cpu().double()-r).norm()/r.norm()) for o,r in zip(actual,ref)]
                            tol={torch.float32:2e-6,torch.float16:.001,torch.bfloat16:.008}[dtype]
                            assert max(err)<tol,(j,sh,dtype,err)
                            assert all((s[:,:p].cpu()==23).all() for s in stores)
                            assert torch.equal(d.cpu(),g)
                            if i==5:
                                errors.append(err)
                first=[v.pop(0) for v in times]
                rows.append(dict(shape=sh,pad=p,dtype=str(dtype),first=first,warm=times,
                                 median=list(map(median,times)),l2=errors[::-1]))
        for bad in [lambda:fwd(u,v,u,n,**args),lambda:bwd(d,u,u,n,**args),
                    lambda:fwd(u,v,z,n+1,**args),lambda:fwd(u,v,z,n,n_cols=n,BLOCK_SIZE=32)]:
            saved=[s.clone() for s in stores]
            try:
                bad()
            except Unsupported:
                assert all(torch.equal(s.view(torch.uint8),t.view(torch.uint8)) for s,t in zip(stores,saved))
            else:
                raise AssertionError('unsafe launch')
        info=dict(mode=mode,sha256=digest,setup=setup,rows=rows,calls=dict(ctx.counts),
                  fallback='0',device='mps',rejected=4)
        print(info['calls'],flush=True)
        return info


if __name__=='__main__':
    mode=sys.argv[1]
    (ROOT/f'outputs/round99/{mode}.json').write_text(json.dumps(run(mode),indent=2,allow_nan=False)+'\n')
