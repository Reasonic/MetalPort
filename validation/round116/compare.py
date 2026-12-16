"""Interleave native dense BF16 SDPA and two paged Metal shaders."""
import hashlib
import json
import math
import os
from pathlib import Path
from contextlib import nullcontext
from statistics import median
import sys
from time import perf_counter
from unittest.mock import patch

import torch
import metalport
from metalport import infer_paged
from validation.round104.measure import HERE

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round116'


def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    old=ROOT/'.cache/round116/before/metalport/infer_paged.metal'
    prior=json.loads((ROOT/'evidence/round115/results.json').read_bytes())
    assert hashlib.sha256(old.read_bytes()).hexdigest()==prior['runtime'][old.name]
    dtype=torch.bfloat16
    sync=torch.mps.synchronize
    # Bind the native callable before dynamic placement wraps SDPA.
    native=torch.nn.functional.scaled_dot_product_attention
    rows=[]
    with metalport.enable('mps',root=HERE,placement=mode) as ctx:
        import batched104
        sync()
        start=perf_counter()
        legacy=torch.mps.compile_shader('#define T bfloat\n#define MASK_BITS 0\n#define COMPENSATE 1\n'+old.read_text()).batch_read
        current=infer_paged._kernel(dtype,0)
        infer_paged._library(dtype,0,True)
        sync()
        setup=perf_counter()-start
        gen=torch.Generator().manual_seed(115)
        for n,d in [(32,64),(256,64),(384,64),(512,128),(768,64),(1024,256),(1536,64),(2048,128),(4096,128)]:
            for offset in (False,True):
                h,g=16,4
                size=min(n,16)
                count=n//size
                def random(*shape):
                    return torch.randn(*shape,device='cpu',generator=gen).to(dtype)
                q=random(1,h,d)
                k,v=random(n,g,d),random(n,g,d)
                if offset:
                    # A common key component adds the same large term to every
                    # logit. Exact softmax probabilities should be unchanged.
                    q[...,0]=4096
                    k[...,0]=4096
                a,b,c=[x.transpose(0,1).unsqueeze(0) for x in (q,k,v)]
                b,c=[t.repeat_interleave(h//g,1) for t in (b,c)]
                logits=(a.double()@b.double().transpose(-1,-2))*d**-.5
                ref=(logits.softmax(-1)@c.double()).squeeze(0).transpose(0,1)
                state=logits.logsumexp(-1).reshape(1,h)/math.log(2)
                dense=[t.contiguous().to('mps') for t in (a,b,c)]
                x=q.to('mps')
                cache=tuple(t.view(count,size,g,d).to('mps') for t in (k,v))
                meta=[torch.tensor(t,dtype=torch.int32,device='cpu') for t in ([0,count],list(range(count)),[size])]
                op=batched104.create('NHD')
                op.plan(*meta,h,g,d,size,q_data_type=dtype)
                single=batched104.create('NHD')
                with patch.object(infer_paged,'_intervals',return_value=1):
                    single.plan(*meta,h,g,d,size,q_data_type=dtype)
                times=[[],[],[]]
                relative=[None]*3
                misses=[None]*3
                for step in range(10):
                    for j in [(step+i)%3 for i in range(3)]:
                        shader=legacy if j==1 else current
                        control=torch._C.DisableTorchFunction() if not j else nullcontext()
                        with control,patch.object(infer_paged,'_kernel',lambda dtype,bits:shader):
                            sync()
                            start=perf_counter()
                            if j==0:
                                result=native(*dense)
                            else:
                                result,lse=(single if j==1 else op).run_return_lse(x,cache)
                            sync()
                            times[j].append(1000*(perf_counter()-start))
                        assert result.is_mps and result.dtype==dtype
                        if not j:
                            result=result.squeeze(0).transpose(0,1)
                        elif j:
                            torch.testing.assert_close(lse.cpu().double(),state,atol=.0001,rtol=1e-6)
                        host=result.cpu()
                        assert host.shape==ref.shape
                        error=float((host.double()-ref).norm()/ref.norm())
                        if j:
                            assert error<.004,(n,offset,error)
                        if step:
                            assert error==relative[j]
                        misses[j]=int((host!=ref.bfloat16()).sum())
                        relative[j]=error
                rows.append(dict(n=n,d=d,offset=offset,relative=relative,misses=misses,
                                 first=[t.pop(0) for t in times],warm=times,median=list(map(median,times))))
        assert not any(key.startswith('attention/') for key in ctx.counts)
        print(mode,[(r['n'],r['offset'],r['misses']) for r in rows])
        return dict(mode=mode,device='mps',fallback='0',rows=rows,setup=setup,calls=dict(ctx.counts))


if __name__=='__main__':
    mode=sys.argv[1]
    (OUT/f'compare-{mode}.json').write_text(json.dumps(run(mode),indent=2,allow_nan=False)+'\n')
