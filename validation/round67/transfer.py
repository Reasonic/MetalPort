"""Transfer pretrained projection weights via one unchanged Diffusers helper."""
import ast
import hashlib
import json
import os
import sys
from statistics import median
from time import perf_counter

import torch
from safetensors import safe_open
import metalport
from measure import ROOT,OUT,BASE,DEST


def extract():
    path=ROOT/'.cache/round60/lib/diffusers/hooks/group_offloading.py'
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    assert digest=='9beaa9a09380eafc16f609ddface59cd1ae27fae507c36d837a469a69281b09f'
    src=path.read_text()
    cls=next(n for n in ast.parse(src).body if isinstance(n,ast.ClassDef) and n.name=='ModuleGroup')
    fn=next(n for n in cls.body if isinstance(n,ast.FunctionDef) and n.name=='_transfer_tensor_to_device')
    code='import torch\nclass ModuleGroup:\n'+''.join(src.splitlines(keepends=True)[fn.lineno-1:fn.end_lineno])
    DEST.mkdir(exist_ok=True)
    (DEST/'helper67.py').write_text(code)
    return digest


def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    digest=extract()
    sys.path.insert(0,str(DEST))
    models=[('fastwan','diffusion_pytorch_model.safetensors',
             'b01c847916349edb53f93338142b78077277140a8247332e354bcf6a00840b49',
             'blocks.0.attn1.to_q'),
            ('qwen','model.safetensors','fdf756fa7fcbe7404d5c60e26bff1a0c8b8aa1f72ced49e7dd0210fe288fb7fe',
             'model.layers.0.self_attn.q_proj')]
    rows=[]
    with metalport.enable('mps',root=DEST,placement=mode) as ctx:
        import helper67
        group=helper67.ModuleGroup()
        group.record_stream=True
        group.onload_device='cuda'
        queue=ctx.default_queue()
        gen=torch.Generator().manual_seed(810)
        for name,file,sha,prefix in models:
            path=ROOT/'.cache/ports'/name/file
            with path.open('rb') as f:
                assert hashlib.file_digest(f,'sha256').hexdigest()==sha
            with safe_open(path,framework='pt') as f:
                a=f.get_tensor(prefix+'.weight').float()
                b=f.get_tensor(prefix+'.bias').float()
            host=torch.randn(33,a.size(1),generator=gen)
            x=host.to('mps')
            ref=host.double()@a.double().T+b.double()
            for nonblocking in (False,True):
                group.non_blocking=nonblocking
                timings=[[],[]]
                errors=[]
                for i in range(7):
                    pair=[]
                    for j in (i%2,1-i%2):
                        w=torch.empty(0,device='mps')
                        bias=torch.empty(0,device='mps')
                        queue.synchronize()
                        t=perf_counter()
                        if j:
                            group._transfer_tensor_to_device(w,a,queue)
                            group._transfer_tensor_to_device(bias,b,queue)
                        else:
                            w=a.to('mps',non_blocking=nonblocking)
                            bias=b.to('mps',non_blocking=nonblocking)
                        y=torch.nn.functional.linear(x,w,bias)
                        del w,bias
                        queue.synchronize()
                        timings[j].append(1000*(perf_counter()-t))
                        assert y.is_mps and not queue._pending
                        pair.append(y.cpu())
                        errors.append(float((pair[-1].double()-ref).norm()/ref.norm()))
                    assert torch.equal(*pair)
                assert max(errors)<1e-4
                rows.append(dict(model=name,sha256=sha,shape=list(a.shape),nonblocking=nonblocking,
                                 exact=True,relative_l2=max(errors),first_ms=[t[0] for t in timings],
                                 warm_ms=[t[1:] for t in timings],median_ms=[median(t[1:]) for t in timings]))
    return dict(mode=mode,device='mps',fallback='0',helper_sha256=digest,rows=rows,calls=dict(ctx.counts))


if __name__=='__main__':
    mode=sys.argv[1]
    r=run(mode)
    print(mode,r['calls'],flush=True)
    (OUT/f'transfer-{mode}.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
