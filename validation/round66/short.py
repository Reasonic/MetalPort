"""Grouped single-query decode with tensors cloned on the device before use."""
import os
import sys
import json
from contextlib import nullcontext
import torch
from extract import OUT,DEST


def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    if mode=='native':
        scope=nullcontext()
    else:
        import metalport
        scope=metalport.enable('mps',root=DEST,placement=mode,external_sdpa=True)
    gen=torch.Generator().manual_seed(761)
    rows=[]
    with torch.inference_mode(),scope as ctx:
        for dtype in (torch.float32,torch.float16,torch.bfloat16):
            for n in (1027,1024,1025,2048,4097):
                d=128
                k,v=torch.randn(2,n+3,4,d,generator=gen).to(dtype)
                q=torch.randn(1,16,d,generator=gen).to(dtype)
                a,z=[t[:n].transpose(0,1).repeat_interleave(4,0) for t in (k,v)]
                score=(q[0].double().unsqueeze(1)*a.double()).sum(-1)*d**-.5
                ref=(score.softmax(-1).unsqueeze(-1)*z.double()).sum(1)
                a,z,q=[t.to('mps') for t in (a,z,q)]
                errs=[]
                for variant in ('plain','plain','plain','mask','float'):
                    torch.mps.synchronize()
                    x,y,w=q[:,:,None].clone(),a[None].clone(),z[None].clone()
                    if variant=='float':
                        x,y,w=x.float(),y.float(),w.float()
                    mask=torch.ones(1,n,device='mps',dtype=torch.bool) if variant=='mask' else None
                    result=torch.nn.functional.scaled_dot_product_attention(x,y,w,attn_mask=mask)
                    assert result.is_mps and result.dtype==x.dtype
                    errs.append(float((result[0,:,0].cpu().double()-ref).norm()/ref.norm()))
                print(dtype,n,max(errs[:3]),errs[3:],flush=True)
                rows.append(dict(dtype=str(dtype),n=n,errors=errs))
        return dict(mode=mode,device='mps',fallback='0',rows=rows,calls=dict(ctx.counts) if ctx else {})


if __name__=='__main__':
    mode=sys.argv[1]
    result=run(mode)
    (OUT/f'short-{mode}.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
