"""Compare the actual bytes with row fusion temporarily disabled."""
from pathlib import Path
import json
import os
import sys
from unittest.mock import patch
import torch
import metalport
from validation.round109.measure import extract,HERE

ROOT=Path(__file__).resolve().parents[2]


def verify(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    digest=extract()
    gen=torch.Generator().manual_seed(109)
    rows=[]
    with metalport.enable('mps',root=HERE,placement=mode) as ctx:
        from loss109 import _kldiv_kernel_backward as fn
        for n,d,b,pad in [(1,1,32,0),(7,127,128,3),(8,128,128,0),(3,257,64,5),(19,4099,256,7),(32,32768,1024,0)]:
            data=torch.randn((n,d+pad),generator=gen).log_softmax(-1)
            for dtype in (torch.float32,torch.float16,torch.bfloat16):
                for flag in (False,True):
                    values=(data if flag else data.exp()).to(dtype)
                    x=values.to('mps')[:,:d]
                    base=torch.full((n,d+pad*2),-7.,device='mps',dtype=dtype)
                    control=base.clone()
                    fused=base[:,pad:pad+d]
                    normal=control[:,pad:pad+d]
                    with patch('metalport.row_fusion.packed_shader',lambda *a,**kw:None):
                        fn[(n,)](x,x.stride(0),normal,normal.stride(0),d,b,flag)
                    fn[(n,)](x,x.stride(0),fused,fused.stride(0),d,b,flag)
                    assert torch.equal(x.cpu(),values[:,:d])
                    assert torch.equal(base.cpu().view(torch.uint8),control.cpu().view(torch.uint8))
                    rows.append(fused.numel())
        assert ctx.counts['triton.rows/torch']==36
        assert ctx.counts['triton.rows/pitched_metal']==ctx.counts['triton.rows/math_metal']==18
        return dict(cases=len(rows),elements=sum(rows),mode=mode,exact=True,sha256=digest,calls=dict(ctx.counts))


if __name__=='__main__':
    mode=sys.argv[1]
    r=verify(mode)
    print(r)
    (ROOT/f'outputs/round110/exact-{mode}.json').write_text(json.dumps(r,indent=2)+'\n')
