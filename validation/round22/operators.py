"""Run upstream multi-output JIT definitions as isolated inference operators."""
import ast
import json
import os
from pathlib import Path
import sys
from time import perf_counter
from statistics import median
import hashlib
import importlib

import torch
import metalport

ROOT = Path(__file__).resolve().parents[2]
CACHE = ROOT/'.cache/round20'
DEST = ROOT/'.cache/round22/triton'
LOCK = json.loads((ROOT/'validation/round20/lock.json').read_bytes())
CASES = {'swiglu.py':'_DWf_DW_dfg_kernel','geglu.py':'_exact_backward_kernel'}


def reference(d,e,g,silu):
    x = e.float()
    activation = torch.nn.functional.silu(x) if silu else torch.nn.functional.gelu(x)
    f = activation.to(d.dtype)
    if silu:
        s = x.sigmoid()
        derivative = s * (1+x*(1-s))
    else:
        derivative = .5 * (1+torch.erf(x/(2**.5))) + x*torch.exp(-x*x/2)/(2*torch.pi)**.5
    return [f*g,d*f,(d.float()*g.float()*derivative).to(d.dtype)]


def extract():
    DEST.mkdir(exist_ok=True,parents=True)
    for file,func in CASES.items():
        path = CACHE/file
        assert hashlib.sha256(path.read_bytes()).hexdigest()==LOCK[file]
        source = path.read_text()
        lines = source.splitlines(keepends=True)
        body = ast.parse(source).body
        node = next(n for n in body if isinstance(n,ast.FunctionDef) and n.name==func)
        imports = [n for n in body if isinstance(n,ast.Import) and n.names[0].name.startswith('triton')]
        text = ''.join(lines[n.lineno-1] for n in imports)+''.join(lines[node.decorator_list[0].lineno-1:node.end_lineno])
        (DEST/(func+'.py')).write_text(text)


def run(mode):
    from metalport.compat import prepare
    extract()
    plan = prepare(DEST)
    if mode=='before':
        assert plan['review_count']>0
        return plan
    assert plan['review_count']==0,plan
    sys.path.insert(0,str(DEST))
    device = 'cpu' if mode=='cpu' else 'mps'
    sync = torch.mps.synchronize if device=='mps' else lambda:None
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    gen = torch.Generator().manual_seed(108)
    rows = []
    with metalport.enable(device,root=DEST,placement=mode if device=='mps' else 'source') as active:
        for file,name in CASES.items():
            fn = getattr(importlib.import_module(name),name)
            for dtype in (torch.float32,torch.float16,torch.bfloat16):
                for n in (1,1023,1024,1025,98304):
                    data = torch.randn(3,n,generator=gen,dtype=dtype)
                    ref = reference(*data,file=='swiglu.py')
                    src = data.to(device)
                    bufs = [torch.full((n+2,),-33.,dtype=dtype,device=device) for _ in range(3)]
                    xs = [t[1:-1] for t in bufs]
                    times = []
                    for step in range(5 if device=='mps' else 1):
                        for x,t in zip(xs,src):
                            x.copy_(t)
                        sync()
                        start = perf_counter()
                        fn[((n+1023)//1024,)](*xs,n,BLOCK_SIZE=1024,LONG_INDEXING=0)
                        sync()
                        if step:
                            times.append(1000*(perf_counter()-start))
                    errors = []
                    for y,target,buf in zip(xs,ref,bufs):
                        assert y.device.type==device and y.dtype==dtype and buf[[0,-1]].eq(-33.).all()
                        tol = {torch.float32:4e-6, torch.float16:.004, torch.bfloat16:.04}[dtype]
                        torch.testing.assert_close(y.cpu(),target,atol=tol,rtol=tol)
                        errors.append(float((y.cpu().float()-target.float()).abs().max()))
                    rows.append(dict(kernel=name,n=n,dtype=str(dtype),errors=errors,ms=times))
    return dict(device=device,torch=torch.__version__,calls=dict(active.counts),trials=rows)


if __name__=='__main__':
    mode = sys.argv[1]
    result = run(mode)
    print(mode,result.get('calls',result.get('findings')))
    (ROOT/'outputs/round22'/('ops-'+mode+'.json')).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
