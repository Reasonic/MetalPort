"""Check transferred matrix products with odd tails and real checkpoint weights."""
from pathlib import Path
import hashlib
import json
import os
import sys
from statistics import median
from time import perf_counter

from safetensors import safe_open
import torch
import metalport
from metalport.compat import prepare

import fixtures

ROOT = Path(__file__).resolve().parents[2]
DIR = ROOT/'.cache/round23/fixtures'
OUT = ROOT/'outputs/round23'
KEYS = {'minilm':'encoder.layer.0.attention.self.query.weight',
        'qwen':'model.layers.0.mlp.gate_proj.weight'}


def data(name,dtype,gen):
    def sample(*shape):
        return torch.randn(shape,dtype=dtype,generator=gen)
    if name=='odd':
        return sample(41,19).T,sample(41,76)[:,1::3]
    if name=='strided':
        return sample(3,59,27).transpose(-1,-2),sample(3,59,83)[:,:,1::2]
    path = ROOT/'.cache/ports'/name/'model.safetensors'
    lock = json.loads((ROOT/'evidence/round22/results.json').read_bytes())['attention']
    with path.open('rb') as f:
        assert hashlib.file_digest(f,'sha256').hexdigest()==lock['flash-'+name+'-source']['sha256'][path.name]
    with safe_open(path,framework='pt') as f:
        w = f.get_tensor(KEYS[name]).to(dtype)
    return sample(2,17,w.shape[1]), w.T.expand(2,-1,-1)


def run(mode):
    DIR.mkdir(exist_ok=True,parents=True)
    for key in ('batch','matrix','plain'):
        (DIR/(key+'.py')).write_text(getattr(fixtures,key.upper()))
    p = prepare(DIR)
    if mode=='before':
        assert len({v['file'] for v in p['findings'] if v['kind']=='review'})==3
        return p
    assert not p['review_count'] and os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    sys.path.insert(0,str(DIR))
    gen = torch.Generator().manual_seed(108)
    rows = []
    with metalport.enable('mps',root=DIR,placement=mode) as active:
        import batch, matrix, plain
        for name in ('odd','strided','minilm','qwen'):
            for dtype in (torch.float16,torch.bfloat16):
                x,w = data(name,dtype,gen)
                kernel,epilogue = ((matrix.project,torch.relu) if name=='odd' else
                    (plain.project,lambda x:x) if name=='minilm' else (batch.project,torch.nn.functional.silu))
                ref = epilogue(x.double() @ w.double())
                def copy(t):
                    if t.stride()[0]==0:
                        return t[0].to('mps').expand_as(t)
                    buf = torch.empty_strided(t.size(),t.stride(),dtype=t.dtype,device='mps')
                    return buf.copy_(t)
                a,b = copy(x),copy(w)
                m,k,n = a.size(-2),a.size(-1),b.size(-1)
                prefix = a.shape[:-2]
                guard = a.new_full((*prefix,n,m+2),-71.)
                out = guard[...,1:-1].transpose(-1,-2)
                grid = ((m+31)//32,(n+31)//32,*prefix)
                args = (a,b,out,m,n,k,*a.stride(),*b.stride(),*out.stride(),32,32,32)
                times = [[],[]]
                first = []
                for i in range(9):
                    for use in (i%2,1-i%2):
                        torch.mps.synchronize()
                        start = perf_counter()
                        if use:
                            kernel[grid](*args)
                        else:
                            out.copy_(epilogue(a.float() @ b.float()).to(dtype))
                        torch.mps.synchronize()
                        ms = 1000*(perf_counter()-start)
                        if i:
                            times[use].append(ms)
                        else:
                            first.append(ms)
                            if not use:
                                baseline = out.cpu()
                assert (guard[...,[0,-1]]==-71).all() and out.device.type=='mps'
                y = out.cpu()
                assert torch.equal(y,baseline) and y.isfinite().all()
                err = (y.double()-ref).abs()
                rel = float(err.norm()/ref.norm())
                assert rel < (.001 if dtype==torch.float16 else .005)
                row = dict(name=name,dtype=str(dtype),shape=[*prefix,m,n,k],strides=[list(t.stride()) for t in (a,b,out)],
                           max_abs_vs_fp64=float(err.max()),relative_l2=rel,exact_vs_mps=True,
                           first_ms=first,ms=times,median_ms=list(map(median,times)))
                rows.append(row)
                print(mode,name,dtype,row['median_ms'],rel,flush=True)
        assert active.counts['triton.matrix/fp32']==72
        return dict(device='mps',torch=torch.__version__,fallback='0',calls=dict(active.counts),rows=rows)


if __name__=='__main__':
    mode = sys.argv[1]
    (OUT/f'{mode}.json').write_text(json.dumps(run(mode),indent=2,allow_nan=False)+'\n')
