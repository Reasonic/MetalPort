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
BASE=ROOT/'.cache/round118'
OUT=ROOT/'outputs/round118'
HERE=BASE/'source'
FILE=HERE/'scale118.py'
sys.path.insert(0,str(HERE))


def extract():
    path=ROOT/'.cache/round48/liger/src/liger_kernel/ops/utils.py'
    text=path.read_bytes()
    assert hashlib.sha256(text).hexdigest()=='e0814e48bce534fc4691266198237a3d0a92c07b63df805d57b6f3759441d032'
    fn,=[f for f in ast.parse(text).body if isinstance(f,ast.FunctionDef) and f.name=='element_mul_kernel']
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
            import scale118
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
    rows=[]
    with metalport.enable('mps',root=HERE,placement=mode) as ctx:
        from scale118 import element_mul_kernel as launch
        for dtype in (torch.float32,torch.float16,torch.bfloat16):
            for r,n,c,b in ((1,13,1,32),(8,127,2,64),(7,257,3,128),(32,4099,2,256)):
                p=n*c+7
                full=((torch.arange(r*p,device='cpu').view(r,p)%79-40).float()/16).to(dtype)
                buf=full.to('mps')
                view=buf[:,3:3+n*c:c]
                scalar=torch.tensor([77.,-0.5],device='mps',dtype=dtype)[1:]
                args=(view,p,scalar,n,b) if c==1 else (view,p,scalar,n,b,c)
                times=[]
                for step in range(6):
                    if step:
                        buf.copy_(full)
                    torch.mps.synchronize()
                    t=perf_counter()
                    launch[(r,)](*args)
                    torch.mps.synchronize()
                    times.append(1000*(perf_counter()-t))
                    expected=full.clone()
                    expected[:,3:3+n*c:c].mul_(-0.5)
                    assert torch.equal(buf.cpu(),expected),(dtype,n,c)
                rows.append(dict(dtype=str(dtype),shape=[r,n],col=c,exact=True,times=times,median=median(times[1:])))
        print(mode,dict(ctx.counts))
        return dict(mode=mode,device='mps',fallback='0',sha256=digest,rows=rows,calls=dict(ctx.counts))


if __name__=='__main__':
    mode=sys.argv[1]
    (OUT/f'liger-{mode}.json').write_text(json.dumps(run(mode),indent=2,allow_nan=False)+'\n')
