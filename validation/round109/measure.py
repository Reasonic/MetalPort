"""Check an unchanged Liger kernel definition on independently pitched rows."""
import ast
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

ROOT=Path(__file__).resolve().parents[2]
BASE=ROOT/'.cache/round109'
OUT=ROOT/'outputs/round109'
HERE=BASE/'source'
FILE=HERE/'loss109.py'
sys.path.insert(0,str(HERE))


def extract():
    path=ROOT/'.cache/round48/liger/src/liger_kernel/ops/kl_div.py'
    text=path.read_bytes()
    assert hashlib.sha256(text).hexdigest()=='18913fad02b66443dbb48f8ac5a8fb4ea3045d23cb9fc4de5d34d1b572b7fe7c'
    fn,=[f for f in ast.parse(text).body if isinstance(f,ast.FunctionDef) and f.name=='_kldiv_kernel_backward']
    body=b''.join(text.splitlines(True)[fn.decorator_list[0].lineno-1:fn.end_lineno])
    HERE.mkdir(exist_ok=True)
    FILE.write_bytes(b'import triton\nimport triton.language as tl\n'+body)
    return hashlib.sha256(body).hexdigest()


def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    digest=extract()
    if mode in ('mpsify','TorchDevice'):
        from validation.round41.segment import competitor
        competitor(mode)
        try:
            import loss109
        except ModuleNotFoundError as exc:
            assert exc.name=='triton'
            return dict(missing=exc.name)
        raise AssertionError('matched run needed')
    import metalport
    from metalport.compat import prepare
    review=prepare(FILE)['review_count']
    if mode=='before':
        assert Path(metalport.__file__).resolve().parent==BASE/'before/metalport' and review
        return dict(review=review,sha256=digest)
    assert not review,prepare(FILE)
    import torch
    from metalport.runtime import Unsupported
    device='cpu' if mode.startswith('cpu-') else 'mps'
    placement=mode.split('-')[-1]
    sync=torch.mps.synchronize if device=='mps' else lambda:None
    if device=='cpu':
        torch.set_num_threads(1)
    samples=[]
    with metalport.enable(device,root=HERE,placement=placement) as ctx:
        start=perf_counter()
        from loss109 import _kldiv_kernel_backward as launch
        sync()
        setup=perf_counter()-start
        gen=torch.Generator().manual_seed(109)
        for n,d,b,pad in [(1,1,32,0),(7,127,128,3),(8,128,128,0),(3,257,64,5),(19,4099,256,7),(32,32768,1024,0)]:
            data=torch.randn((n,d+pad),generator=gen).log_softmax(-1)
            for dtype in (torch.float32,torch.float16,torch.bfloat16):
                for flag in (False,True):
                    values=(data if flag else data.exp()).to(dtype)
                    x=values.to(device)[:,:d]
                    base=torch.full((n,d+pad*2),-7.,device=device,dtype=dtype)
                    out=base[:,pad:pad+d]
                    gold=values[:,:d].double()
                    gold=-(gold.exp() if flag else gold)
                    trials=[[],[]]
                    for i in range(5):
                        for j in (i%2,1-i%2):
                            out.fill_(float('nan'))
                            sync()
                            t=perf_counter()
                            if j:
                                launch[(n,)](x,x.stride(0),out,out.stride(0),d,b,flag)
                            else:
                                out.copy_(-x.float().exp() if flag else -x.float())
                            sync()
                            trials[j].append(1000*(perf_counter()-t))
                            assert out.device.type==device and out.dtype==dtype
                            error=float((out.cpu().double()-gold).norm()/gold.norm())
                            assert error < {torch.float32:2e-6,torch.float16:.002,torch.bfloat16:.006}[dtype],error
                            if j:
                                err=error
                    assert torch.equal(x.cpu(),values[:,:d])
                    if pad:
                        assert (base[:,:pad]==-7.).all() and (base[:,-pad:]==-7.).all()
                    samples.append(dict(rows=n,width=d,block=b,pad=pad,log=flag,dtype=str(dtype),l2=err,
                                        first=[v.pop(0) for v in trials],warm=trials,median=list(map(median,trials))))
        saved=out.clone()
        for grid,pitch,flag in [((n+1,),d,True),((n,),d-1,False),((n,),d,1)]:
            try:
                launch[grid](x,pitch,out,d,d,b,flag)
            except Unsupported:
                assert torch.equal(saved,out)
            else:
                raise AssertionError('invalid launch accepted')
        return dict(device=device,mode=placement,sha256=digest,setup_s=setup,fallback='0',
                    calls=dict(ctx.counts),rows=samples)


if __name__=='__main__':
    mode=sys.argv[1]
    r=run(mode)
    print(mode,r.get('calls',r))
    (OUT/f'{mode}.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
