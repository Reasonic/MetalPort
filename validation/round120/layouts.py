"""Mixed value width and independent KV storage against full CPU FP64 attention."""
from pathlib import Path
from statistics import median
import os
import json
import sys
from time import perf_counter
from unittest.mock import patch

import torch
import metalport
from metalport.sdpa_layout import checked,SDPA
from metalport.infer_paged import dense_decode

OUT=Path(__file__).resolve().parents[2]/'outputs/round120'


@torch.inference_mode()
def main(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    rng=torch.Generator().manual_seed(120)
    rows=[]
    with metalport.enable('mps',root=Path(__file__).parent/'callers',placement=mode if mode!='before' else 'source') as ctx:
        for dtype in (torch.float16,torch.bfloat16):
            for n,d,dv,h,g,m in ((1025,192,128,8,2,3),(4097,33,137,4,4,2),
                                 (8193,128,64,8,2,8),(32768,64,129,4,2,1)):
                q=torch.randn(1,h,m,d,generator=rng,device='cpu').to(dtype)
                k=torch.randn(1,g,n,d,generator=rng,device='cpu').to(dtype)
                v=torch.randn(1,g,n,dv,generator=rng,device='cpu').to(dtype)
                bias=torch.randn(1,h,m,n,generator=rng,device='cpu')
                bias[...,::5]=-torch.inf
                if m>1:
                    bias[:,:,0,:]=-torch.inf
                oracle=SDPA(q.double(),k.double().repeat_interleave(h//g,1),
                            v.double().repeat_interleave(h//g,1),bias.double())
                def layout(x,nhd):
                    if nhd:
                        x=x.transpose(1,2).contiguous()
                    buf=torch.empty(x.numel()+7,dtype=dtype,device='mps')
                    y=buf[7:].view_as(x).copy_(x)
                    return y.transpose(1,2) if nhd else y
                for order in range(4):
                    a,b,c,z=q.to('mps'),layout(k,order&1),layout(v,order&2),bias.to('mps')
                    if mode=='before':
                        assert dense_decode(a,b,c,z,None) is None
                        rows.append(dict(skipped=True))
                        continue
                    kwargs={'enable_gqa':True} if g<h else {}
                    times=[]
                    with patch('metalport.sdpa_layout.SDPA',side_effect=AssertionError('delegated')):
                        for _ in range(6):
                            torch.mps.synchronize()
                            start=perf_counter()
                            y=checked(a,b,c,z,**kwargs)
                            torch.mps.synchronize()
                            times.append((perf_counter()-start)*1000)
                            assert y.shape==oracle.shape and y.is_mps
                            if m>1:
                                assert not y[:,:,0].count_nonzero()
                            error=float((y.cpu().double()-oracle).norm()/oracle.norm())
                            assert error<.004,error
                            if order or len(times)>1:
                                assert torch.equal(y,first)
                            first=y
                    rows.append(dict(dtype=str(dtype),keys=n,width=d,value_width=dv,h=h,g=g,m=m,order=order,
                                     relative_l2=error,times=times,median=median(times[1:]),layouts_exact=True))
        report=dict(mode=mode,rows=rows,fallback='0',calls=dict(ctx.counts))
    print(mode,len(rows),report['calls'])
    (OUT/f'layouts-{mode}.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main(sys.argv[1])
