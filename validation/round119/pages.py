"""Cross-check physical page addressing against dense KV and CPU FP64."""
import json
import math
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import torch
import metalport
from metalport.infer_paged import BatchDecodeWithPagedKVCacheWrapper,dense_decode

OUT=Path(__file__).resolve().parents[2]/'outputs/round119'


@torch.inference_mode()
def main(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    gen=torch.Generator().manual_seed(119)
    rows=[]
    sync=torch.mps.synchronize
    with metalport.enable('mps',placement=mode,root=Path(__file__).parent/'callers') as ctx:
        wrapper=BatchDecodeWithPagedKVCacheWrapper(torch.empty(256,device='mps',dtype=torch.uint8))
        for dtype in (torch.float16,torch.bfloat16):
            for n,h in ((4097,8),(12289,16),(32768,64)):
                count=(n+127)//128
                order=torch.randperm(count*2,generator=gen,device='cpu')
                ptr=torch.tensor([0,count,2*count],device='cpu',dtype=torch.int32)
                last=torch.full((2,),1+(n-1)%128,device='cpu',dtype=torch.int32)
                wrapper.plan(ptr,order.int(),last,h,1,128,128,q_data_type=dtype)
                cache=torch.randn((2*count,2,128,1,128),generator=gen,device='cpu').to(dtype)
                q=torch.randn((2,h,128),generator=gen,device='cpu').to(dtype)
                k,v=cache[order].transpose(0,1).reshape(2,2,-1,128)[:,:,:n].contiguous()
                score=q.double()@k.double().transpose(-1,-2)/math.sqrt(128)
                expected=score.softmax(-1)@v.double()
                state=score.logsumexp(-1)/math.log(2)
                a,b,c,p=[t.to('mps') for t in (q,k[:,None],v[:,None],cache)]
                times=[[],[]]
                worst=[0.,0.]
                for j in range(6):
                    for idx in (j%2,1-j%2):
                        sync()
                        start=perf_counter()
                        if idx:
                            result=dense_decode(a.unsqueeze(2),b,c,None,None).squeeze(2)
                        else:
                            result,lse=wrapper.run_return_lse(a,p)
                        sync()
                        times[idx].append(1000*(perf_counter()-start))
                        if not idx:
                            torch.testing.assert_close(lse.cpu().double(),state,atol=.00002,rtol=1e-5)
                        err=float((result.cpu().double()-expected).norm()/expected.norm())
                        assert err<.004
                        worst[idx]=max(worst[idx],err)
                        if idx==j%2:
                            initial=result
                        else:
                            assert torch.equal(result,initial)
                rows.append(dict(dtype=str(dtype),n=n,heads=h,times=times,median=[median(t[1:]) for t in times],
                                 worst=worst,exact_pair=True))
                print(mode,dtype,n,rows[-1]['median'],worst,flush=True)
        report=dict(device='mps',mode=mode,fallback='0',calls=dict(ctx.counts),rows=rows)
        (OUT/f'pages-{mode}.json').write_text(json.dumps(report,allow_nan=False,indent=2)+'\n')


if __name__=='__main__':
    main(sys.argv[1])
