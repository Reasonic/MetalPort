"""Packed attention masks at byte-unaligned row and tile boundaries."""
from pathlib import Path
import json
import os
import sys
from statistics import median
from time import perf_counter
import torch
import numpy as np
import metalport
from metalport.compat import prepare

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'outputs/round56'


def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    reviews=prepare(HERE/'caller56.py')['review_count']
    if mode=='before':
        assert reviews>0
        return dict(review=reviews)
    assert reviews==0
    gen=torch.Generator().manual_seed(73)
    sync=torch.mps.synchronize
    rows=[]
    with metalport.enable('mps',root=HERE,placement=mode) as state:
        import caller56
        for dtype in (torch.float16,torch.bfloat16,torch.float32):
            for m,n in ((1,7),(9,17),(37,13),(521,1027)):
                mask=torch.rand(m,n,generator=gen)<.56
                if m>1:
                    mask[1]=False
                packed=np.packbits(mask.numpy().flatten(),bitorder='little')
                valid=mask.to('mps')
                y=caller56.compress(valid)
                assert y.is_mps and y.dtype==torch.uint8
                np.testing.assert_array_equal(y.cpu().numpy(),packed)
                q,k,v=[torch.randn(s,generator=gen).to(dtype) for s in [(m,8,32),(n,2,32),(n,2,24)]]
                scores=torch.einsum('ihd,jhd->hij',q.double(),k.double().repeat_interleave(4,1))/32**.5
                p=scores.masked_fill(~mask,-torch.inf).softmax(-1).nan_to_num()
                gold=torch.einsum('hij,jhd->ihd',p,v.double().repeat_interleave(4,1))
                args=[t.to('mps') for t in (q,k,v)]
                samples=[[],[]]
                for i in range(5):
                    for j in (i%2,1-i%2):
                        sync()
                        start=perf_counter()
                        if j:
                            out=caller56.serve(*args,y)
                        else:
                            out=caller56.single_prefill_with_kv_cache(*args,custom_mask=valid)
                        sync()
                        samples[j].append(1000*(perf_counter()-start))
                        assert out.is_mps and out.dtype==dtype
                        if not i and not j:
                            ref=out.cpu()
                        torch.testing.assert_close(out.cpu(),ref,atol=0,rtol=0)
                rel=float((ref.double()-gold).norm()/gold.norm().clamp_min(1e-8))
                assert rel<{torch.float32:2e-5,torch.float16:.003,torch.bfloat16:.02}[dtype]
                rows.append(dict(shape=[m,n],dtype=str(dtype),bytes=y.numel(),relative_l2=rel,exact=True,
                                 first_ms=[x[0] for x in samples],warm_ms=[x[1:] for x in samples],
                                 median_ms=[median(x[1:]) for x in samples]))
        return dict(mode=mode,device='mps',fallback='0',rows=rows,calls=dict(state.counts))


if __name__=='__main__':
    mode=sys.argv[1]
    row=run(mode)
    print(mode,row.get('calls',row))
    (OUT/(mode+'.json')).write_text(json.dumps(row,indent=2,allow_nan=False)+'\n')
