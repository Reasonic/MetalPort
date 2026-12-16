"""Crossover and bitwise checks for query tiles, including a split scratch buffer."""
import json
import os
from pathlib import Path
from statistics import median
import sys
from unittest.mock import patch

import torch
import metalport
from validation.round98.routed import prior
from metalport.sdpa_layout import checked

OUT=Path(__file__).resolve().parents[2]/'outputs/round120'


@torch.inference_mode()
def main(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    gen=torch.Generator().manual_seed(4120)
    rows=[]
    with metalport.enable('mps',root=Path(__file__).parent/'callers',placement=mode) as ctx:
        for dtype in (torch.float16,torch.bfloat16):
            for m in (2,3,4):
                for d in (64,128,192,256):
                    for use_mask in (False,True):
                        n=4099 if use_mask else 2048
                        b,h,g=2,12,3
                        if m==4 and d==128 and use_mask:
                            b,h,g,n=1,36,2,32768
                        def tensor(*shape):
                            return torch.randn(*shape,generator=gen,device='cpu').to('mps',dtype)
                        q=tensor(b,m,h,d).transpose(1,2)
                        k=tensor(b,n,g,d).transpose(1,2) if d<=128 else tensor(b,g,n,d)
                        v=tensor(b,g,n,128) if d in (64,192) else tensor(b,n,g,128).transpose(1,2)
                        mask=None
                        if use_mask:
                            mask=(torch.rand(b,h,m,n,device='cpu',generator=gen)>.25).to('mps')
                            mask[:,:,0,:]=False
                            mask[:,:,:,-1]=False
                            v[:,:,-1]=torch.nan
                        def run():
                            return checked(q,k,v,mask,enable_gqa=True)
                        times=[[],[]]
                        for step in range(7):
                            for j in (step%2,1-step%2):
                                with patch('metalport.infer_paged._tile',lambda *args:(m,d) if j else None):
                                    out,ms=prior.timed(run)
                                assert out.isfinite().all() and out.is_mps
                                times[j].append(ms)
                                if not (step or j):
                                    first=out
                                assert torch.equal(out,first),(m,d,n,dtype,(out-first).abs().max())
                        rows.append(dict(dtype=str(dtype),m=m,d=d,n=n,heads=h,mask=use_mask,times=times,
                                         median=[median(t[1:]) for t in times],exact=True))
        result=dict(rows=rows,calls=dict(ctx.counts),mode=mode,fallback='0',device='mps')
        print(mode,len(rows),dict(ctx.counts),flush=True)
    (OUT/f'tiles-{mode}.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main(sys.argv[1])
