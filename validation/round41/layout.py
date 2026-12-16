"""Probe short queries with interleaved keys and values independently of any model."""
import json
import os
from pathlib import Path
import sys
import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa

HERE=Path(__file__).resolve().parent
OUT=HERE.parents[1]/'outputs/round41'
assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'


def probe():
    g=torch.Generator().manual_seed(241)
    rows=[]
    for batch,h,w in [(1024,4,96),(6,2,64),(2,4,32),(3,8,128)]:
        for n in (1,4,8,9,16):
            q=torch.randn(batch,n,h,w,generator=g).transpose(1,2)
            kv=torch.randn(batch,16,3,h,w,generator=g)
            k,v=[t.transpose(1,2) for t in kv.unbind(2)[1:]]
            ref=sdpa(q,k,v)
            a=q.to('mps')
            b,c=[t.transpose(1,2) for t in kv.to('mps').unbind(2)[1:]]
            def err(*ts):
                out=sdpa(*ts)
                assert out.is_mps
                return (out.cpu()-ref).abs().max().item()
            rows.append(dict(shape=list(q.shape),native=err(a,b,c),q=err(a.contiguous(),b,c),
                             kv=err(a,b.contiguous(),c.contiguous()),all=err(a.contiguous(),b.contiguous(),c.contiguous())))
    print([(t['shape'],*[round(t[k],4) for k in ('native','q','kv','all')]) for t in rows])
    return rows


if __name__=='__main__':
    with torch.inference_mode():
        (OUT/'layout.json').write_text(json.dumps(probe(),allow_nan=False))
