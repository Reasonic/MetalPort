"""Check rank-four MPS short-query attention against FP32 CPU results."""
import json
import os
import sys
from pathlib import Path
import torch
import torch.nn.functional as F
from extract import OUT

assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
mode=sys.argv[1]
rows=[]
with torch.inference_mode():
    gen=torch.Generator().manual_seed(713)
    fn=F.scaled_dot_product_attention
    if mode=='guarded':
        from metalport.sdpa_layout import checked as fn
    for dtype in (torch.float16,torch.bfloat16,torch.float32):
        for d in (64,128):
            for n in (127,511,512,513,1023,1024,1025,1027,2048):
                q=torch.randn(1,16,1,d,generator=gen).to(dtype)
                k,v=torch.randn(2,1,16,n,d,generator=gen).to(dtype)
                ref=F.scaled_dot_product_attention(q.float(),k.float(),v.float())
                x,y,z=[a.to('mps') for a in (q,k,v)]
                assert all(t.is_contiguous() and t.storage_offset()==0 for t in (x,y,z))
                pred=fn(x,y,z)
                diff=float((pred.float().cpu()-ref).norm()/ref.norm())
                assert pred.is_mps and pred.dtype==dtype
                if diff>.01:
                    print(dtype,d,n,diff,flush=True)
                rows.append(dict(dtype=str(dtype),d=d,n=n,relative_l2=diff))
(OUT/f'probe-{mode}.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')
