"""Probe short-query attention with replicated KV heads and varying lengths."""
import json
from pathlib import Path
import os
import sys
from contextlib import nullcontext

import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa
from extract import OUT,DEST


def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    if mode=='native':
        scope=nullcontext()
    else:
        import metalport
        scope=metalport.enable('mps',root=DEST,placement=mode,external_sdpa=True)
    rows=[]
    gen=torch.Generator().manual_seed(761)
    with torch.inference_mode(),scope as ctx:
        for dtype in (torch.float32,torch.float16,torch.bfloat16):
            for d in (64,128):
                for n in (127,511,512,513,1023,1024,1025,1027,2048,4097):
                    q=torch.randn(1,16,1,d,generator=gen).to(dtype)
                    k,v=torch.randn(2,n+3,4,d,generator=gen).to(dtype)
                    kv=[t[:n].transpose(0,1).repeat_interleave(4,0)[None] for t in (k,v)]
                    ref=sdpa(q.float(),kv[0].float(),kv[1].float())
                    query=q.to('mps')
                    a,b=[t.to('mps') for t in kv]
                    errors=[]
                    for i in range(3):
                        result=sdpa(query,a,b)
                        assert result.is_mps and result.dtype==dtype
                        errors.append(float((result.float().cpu()-ref).norm()/ref.norm()))
                    if max(errors)>.01:
                        print(dtype,d,n,errors,flush=True)
                    rows.append(dict(dtype=str(dtype),d=d,n=n,errors=errors))
        return dict(mode=mode,device='mps',fallback='0',rows=rows,calls=dict(ctx.counts) if ctx else {})


if __name__=='__main__':
    mode=sys.argv[1]
    result=run(mode)
    (OUT/f'long-{mode}.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
