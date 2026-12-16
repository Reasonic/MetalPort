"""Masked irregular and shared prefix pages, compared with reconstructed dense attention."""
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
OUT=ROOT/'outputs/round111'
HERE=ROOT/'validation/round107/callers'
sys.path.insert(0,str(HERE))


def reference(q,k,v,locations,h,g,masks,cap,dtype,counts):
    results=[]
    states=[]
    for x,idx,mask in zip(q.split(counts),locations,masks):
        n=x.size(0)
        a,b=(t.flatten(0,1).index_select(0,idx).to(dtype).permute(1,0,2) for t in (k,v))
        grouped=x.to(dtype).reshape(n,g,h//g,-1).transpose(0,1).reshape(g,-1,x.size(-1))
        z=(grouped@a.transpose(-1,-2)).view(g,n,h//g,-1)*x.size(-1)**-.5
        if cap:
            z=cap*torch.tanh(z/cap)
        z=z.masked_fill(~mask[:,None],-torch.inf)
        prob=z.softmax(-1).masked_fill(~mask[:,None],0.).reshape(g,-1,len(idx))
        results.append((prob@b).view(g,n,h//g,-1).transpose(0,1).reshape_as(x))
        states.append(torch.logsumexp(z,-1).transpose(0,1).reshape(n,h)/math.log(2))
    return torch.cat(results),torch.cat(states)


def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    review=prepare(HERE/'prefill107.py')['review_count']
    if mode=='before':
        from metalport.runtime import Unsupported
        assert not review and Path(metalport.__file__).resolve().parent==ROOT/'.cache/round111/before/metalport'
        with metalport.enable('mps',root=HERE,placement='source'):
            import prefill107
            op=prefill107.create('NHD')
            m=[torch.tensor(v,dtype=torch.int32,device='cpu') for v in ([0,2],[0,1],[0],[2])]
            for k,v in (('custom_mask',torch.ones(4,dtype=torch.bool,device='cpu')),
                        ('packed_custom_mask',torch.tensor([15],dtype=torch.uint8,device='cpu'))):
                try:
                    op.plan(*m,4,1,16,2,**{k:v})
                except Unsupported:
                    continue
                raise AssertionError('previous runtime accepted custom masks')
        return dict(rejected=2)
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
    gen=torch.Generator().manual_seed(111)
    with metalport.enable('mps',root=HERE,placement=mode) as ctx:
        import prefill107
        # Unequal lengths, unaligned rows, shared pages and unequal Q and K.
        for i,(size,lengths,counts,h,g,d,causal,cap) in enumerate([
                (1,[1,2,17],[1,2,14],4,1,32,True,0.),
                (8,[3,9,127,66],[3,5,15,8],6,2,64,False,1.75),
                (16,[16,17,514],[23,5,17],14,2,64,True,0.),
                (16,[219,2049,4096],[18,7,6],8,2,128,False,2.5),
                (32,[1027],[31],8,4,128,True,0.),
                (8,[37],[11],6,3,80,False,1.25)]):
            masks=[]
            for length,count in zip(lengths,counts):
                allowed=torch.rand(count,length,generator=gen)>.42
                allowed[:,-1]=True
                if count>1:
                    allowed[0]=False
                masks.append(allowed)
            flat=torch.cat([t.flatten() for t in masks])
            gpu_masks=[t.to('mps') for t in masks]
            for dtype in (torch.float32,torch.float16,torch.bfloat16):
                q,k,v,meta,locations=case(gen,size,lengths,h,g,d,dtype)
                q=torch.randn((sum(counts),h,d),generator=gen).to(dtype)
                meta.insert(0,torch.tensor([0,*counts]).cumsum(0,dtype=torch.int32))
                gold=reference(q,k,v,locations,h,g,masks,cap,torch.float64,counts)
                x,a,b=[t.to('mps') for t in (q,k,v)]
                loc=[idx.to('mps') for idx in locations]
                for layout in ('NHD','HND'):
                    tensors=(a,b) if layout=='NHD' else tuple(t.transpose(1,2).contiguous() for t in (a,b))
                    op=prefill107.create(layout)
                    for packed in (True,False):
                        cache=torch.stack(tensors,1) if packed else tensors
                        m=[t.to('mps') if packed else t.clone() for t in meta]
                        bits=len(counts)==1
                        if bits:
                            import numpy as np
                            mask=torch.from_numpy(np.packbits(flat.numpy(),bitorder='little'))
                        else:
                            mask=flat.clone()
                        if packed:
                            mask=mask.to('mps')
                        key='packed_custom_mask' if bits else 'custom_mask'
                        sync()
                        t=perf_counter()
                        op.plan(*m,h,g,d,size,causal=causal,logits_soft_cap=cap,q_data_type=dtype,**{key:mask})
                        sync()
                        plan=1000*(perf_counter()-t)
                        mask.zero_()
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
                                    y,l=reference(x,a,b,loc,h,g,gpu_masks,cap,torch.float32,counts)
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
                        rows.append(dict(counts=counts,causal=causal,size=size,lengths=lengths,h=h,g=g,d=d,bits=bits,cap=cap,layout=layout,
                                         packed=packed,dtype=str(dtype),l2=error,plan_ms=plan,first=[s.pop(0) for s in times],
                                         warm=times,median=list(map(median,times))))
        print(mode,len(rows),dict(ctx.counts))
        return dict(mode=mode,device='mps',fallback='0',calls=dict(ctx.counts),rows=rows)


if __name__=='__main__':
    mode=sys.argv[1]
    (OUT/f'{mode}.json').write_text(json.dumps(run(mode),indent=2,allow_nan=False)+'\n')
