"""Read-only irregular and shared prefix pages, compared with reconstructed dense attention."""
import json
import math
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

if __name__=='__main__' and sys.argv[1] in ('mpsify','TorchDevice'):
    from validation.round41.segment import competitor
    competitor(sys.argv[1])

import torch
import metalport
from metalport.compat import prepare

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round107'
HERE=Path(__file__).resolve().parent/'callers'
sys.path.insert(0,str(HERE))


def reference(q,k,v,locations,h,g,window,cap,dtype,counts,causal):
    results=[]
    states=[]
    for x,idx in zip(q.split(counts),locations):
        n=x.size(0)
        a,b=(t.flatten(0,1).index_select(0,idx).to(dtype).permute(1,0,2) for t in (k,v))
        grouped=x.to(dtype).reshape(n,g,h//g,-1).transpose(0,1).reshape(g,-1,x.size(-1))
        z=(grouped@a.transpose(-1,-2)).view(g,n,h//g,-1)*x.size(-1)**-.5
        if cap:
            z=cap*torch.tanh(z/cap)
        if causal:
            # Align the lower right of the full rectangular score matrix.
            mask=torch.ones((n,len(idx)),device=q.device,dtype=torch.bool).tril(len(idx)-n)
            if window>=0:
                mask=mask.triu(len(idx)-n-window)
            z=z.masked_fill(~mask[:,None],-torch.inf)
        prob=z.softmax(-1).reshape(g,-1,len(idx))
        results.append((prob@b).view(g,n,h//g,-1).transpose(0,1).reshape_as(x))
        states.append(torch.logsumexp(z,-1).transpose(0,1).reshape(n,h)/math.log(2))
    return torch.cat(results),torch.cat(states)


def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    review=prepare(HERE/'prefill107.py')['review_count']
    if mode=='before':
        assert review
        return dict(review=review)
    assert not review
    if mode in ('mpsify','TorchDevice'):
        try:
            import prefill107
        except ModuleNotFoundError as e:
            assert e.name=='flashinfer'
            return dict(missing=e.name)
        raise AssertionError('matched run needed')
    from validation.round104.measure import case
    sync=torch.mps.synchronize
    rows=[]
    gen=torch.Generator().manual_seed(107)
    with metalport.enable('mps',root=HERE,placement=mode) as ctx:
        import prefill107
        patterns=[([1,2,14],True),([3,5,15,8],True),([23,5,17],False),
                  ([3,9,31],True),([18,7,6],False),([7,16],True)]
        for i,(size,lengths,h,g,d,w,cap) in enumerate([
                (1,[1,2,17],4,1,32,-1,0.),(8,[3,9,127,66],6,2,64,17,1.75),
                (16,[16,17,514],14,2,64,-1,0.),(32,[9,53,1027],8,4,128,0,0.),
                (16,[219,2049,4096],8,2,128,-1,2.5),(32,[7,4163],6,3,80,118,0.)]):
            for dtype in (torch.float32,torch.float16,torch.bfloat16):
                q,k,v,meta,locations=case(gen,size,lengths,h,g,d,dtype)
                counts,causal=patterns[i]
                q=torch.randn((sum(counts),h,d),generator=gen).to(dtype)
                meta.insert(0,torch.tensor([0,*counts]).cumsum(0,dtype=torch.int32))
                gold=reference(q,k,v,locations,h,g,w,cap,torch.float64,counts,causal)
                x,a,b=[t.to('mps') for t in (q,k,v)]
                loc=[idx.to('mps') for idx in locations]
                for layout in ('NHD','HND'):
                    tensors=(a,b) if layout=='NHD' else tuple(t.transpose(1,2).contiguous() for t in (a,b))
                    op=prefill107.create(layout)
                    for packed in (True,False):
                        cache=torch.stack(tensors,1) if packed else tensors
                        m=[t.to('mps') if packed else t.clone() for t in meta]
                        sync()
                        t=perf_counter()
                        op.plan(*m,h,g,d,size,causal=causal,window_left=w,logits_soft_cap=cap,q_data_type=dtype)
                        sync()
                        plan=1000*(perf_counter()-t)
                        for vec in m:
                            vec.fill_(-1)
                        backing=[torch.full((t.numel()+8,),-41.,device='mps',dtype=kind) for t,kind in zip(gold,(dtype,torch.float32))]
                        out,state=[s[4:-4].reshape_as(y) for s,y in zip(backing,gold)]
                        times=[[],[]]
                        for trial in range(5):
                            for j in (trial%2,1-trial%2):
                                sync()
                                t=perf_counter()
                                if j:
                                    y,l=op.run_return_lse(x,cache,out=out,lse=state) if packed else op.run(x,cache,return_lse=True)
                                else:
                                    y,l=reference(x,a,b,loc,h,g,w,cap,torch.float32,counts,causal)
                                sync()
                                times[j].append(1000*(perf_counter()-t))
                                assert y.is_mps and l.is_mps and l.dtype==torch.float32
                                if j:
                                    assert y.dtype==dtype and (not packed or y is out and l is state)
                                    assert all((s[:4]==-41.).all() and (s[-4:]==-41.).all() for s in backing)
                                err=float((y.cpu().double()-gold[0]).norm()/gold[0].norm())
                                assert err<(.00006 if dtype==torch.float32 else .004),(i,layout,packed,dtype,err)
                                torch.testing.assert_close(l.cpu().double(),gold[1],atol=.0001,rtol=1e-5)
                                if j:
                                    error=err
                        rows.append(dict(counts=counts,causal=causal,size=size,lengths=lengths,h=h,g=g,d=d,window=w,cap=cap,layout=layout,
                                         packed=packed,dtype=str(dtype),l2=error,plan_ms=plan,first=[s.pop(0) for s in times],
                                         warm=times,median=list(map(median,times))))
        print(mode,len(rows),dict(ctx.counts))
        return dict(mode=mode,device='mps',fallback='0',calls=dict(ctx.counts),rows=rows)


if __name__=='__main__':
    mode=sys.argv[1]
    (OUT/f'{mode}.json').write_text(json.dumps(run(mode),indent=2,allow_nan=False)+'\n')
