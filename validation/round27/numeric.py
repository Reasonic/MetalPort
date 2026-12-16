"""Measure BF16 error with the same tensors and direct FP32 reference."""
from pathlib import Path
import json
import os
import sys
from time import perf_counter
from statistics import median
import torch
from torch.nn import functional as F
import metalport
from metalport import fp8

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(ROOT/'tests'))
from test_fp8_storage import cases


def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    table={}
    rows=[]
    with metalport.enable('mps',root=Path(__file__).parent,placement=mode) as active:
        import backend
        for dt in [torch.float8_e4m3fn,torch.float8_e5m2]:
            expected,probe=cases(dt)
            y=fp8.decode(torch.arange(256,dtype=torch.uint8).to('mps').view(dt))
            torch.testing.assert_close(y.cpu(),expected,rtol=0,atol=0,equal_nan=True)
            for sat in (True,False):
                high=torch.finfo(dt).max
                v=fp8.encode(probe.to('mps'),dt,saturate=sat).view(torch.uint8).cpu()
                assert torch.equal(v,(probe.clamp(-high,high) if sat else probe).to(dt).view(torch.uint8))
            table[str(dt)]=dict(decoded=256,encoded_per_policy=probe.numel(),policies=['cast','saturate'])
        gen=torch.Generator().manual_seed(108)
        for n,w in ((1,16),(17,64),(103,128)):
            x=torch.randn(2,n,w,generator=gen).bfloat16()
            r=torch.randn(2,n,w,generator=gen)
            weight=torch.randn(w,generator=gen)
            s=x.float()+r
            ref=(s*torch.rsqrt(s.square().mean(-1,keepdim=True)+1e-6)*weight).bfloat16()
            q=ref.float().view(2,n,-1,16).transpose(1,2)
            target=F.scaled_dot_product_attention(q,q,q,is_causal=True).transpose(1,2)
            a,b,c=[v.to('mps') for v in (x,r,weight)]
            def native():
                with torch.autocast('mps',dtype=torch.bfloat16):
                    t=a.float()+b
                    z=(t*torch.rsqrt(t.square().mean(-1,keepdim=True)+1e-6)*c).bfloat16()
                    u=z.view(2,n,-1,16).transpose(1,2)
                    return F.scaled_dot_product_attention(u,u,u,is_causal=True).transpose(1,2),t,z.float().sum(-1)
            ms=[[],[]]
            errors=[]
            for i in range(9):
                for which in (i%2,1-i%2):
                    torch.mps.synchronize()
                    start=perf_counter()
                    out,res,red=backend.norm(a,b,c) if which else native()
                    torch.mps.synchronize()
                    elapsed=(perf_counter()-start)*1000
                    if i:
                        ms[which].append(elapsed)
                    if i==8:
                        assert out.is_mps and out.dtype==torch.bfloat16 and res.dtype==red.dtype==torch.float32
                        error=out.cpu().float()-target
                        errors.append(dict(max_abs=error.abs().max().item(),relative_l2=(error.norm()/target.norm()).item()))
                        if which:
                            torch.testing.assert_close(out.cpu().float(),target,rtol=.02,atol=.025)
            rows.append(dict(n=n,width=w,errors=errors,ms=ms,median_ms=list(map(median,ms))))
        assert active.counts['attention/bf16_to_fp32']==27
        return dict(rows=rows,table=table,calls=dict(active.counts),mode=mode,device='mps',fallback='0')


if __name__=='__main__':
    mode=sys.argv[1]
    r=run(mode)
    print(mode,r['rows'][-1]['errors'],r['rows'][-1]['median_ms'])
    (ROOT/f'outputs/round27/numeric-{mode}.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
