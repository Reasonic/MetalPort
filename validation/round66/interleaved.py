"""Replay the allocation order from the dense cache control, independent of custom ops."""
import json
import os
import sys
from contextlib import nullcontext

import torch

from extract import DEST,OUT


def case(rows,dtype,b,d,h,group,lengths,alibi,gen):
    head=h*group
    n=len(lengths)
    count=sum((s+b-1)//b for s in lengths)
    physical=torch.randperm(count,generator=gen).tolist()
    table=torch.full((n,(max(lengths)+b-1)//b),-1,dtype=torch.int32)
    slots=[]
    for i,size in enumerate(lengths):
        for j in range((size+b-1)//b):
            page=physical.pop()
            table[i,j]=page
            slots.extend(range(page*b,page*b+min(b,size-j*b)))
    k,v=torch.randn(2,len(slots)+3,h,d,generator=gen).to(dtype)
    q=torch.randn(n,head,d,generator=gen).to(dtype)
    gold=torch.full((2,count*b,h,d),-7,dtype=dtype)
    gold[0,slots]=k[:len(slots)]
    gold[1,slots]=v[:len(slots)]
    slopes=torch.linspace(.001,.1,head) if alibi else None
    refs=[]
    dense=[]
    start=0
    for i,size in enumerate(lengths):
        a=k[start:start+size].transpose(0,1).repeat_interleave(group,0)
        z=v[start:start+size].transpose(0,1).repeat_interleave(group,0)
        start+=size
        logits=(q[i].double().unsqueeze(1)*a.double()).sum(-1)*d**-.5
        bias=slopes[:,None]*(torch.arange(size)-size+1) if alibi else None
        if alibi:
            logits+=bias.double()
        e=(logits-logits.amax(-1,keepdim=True)).exp()
        probs=e/(e.sum(-1,keepdim=True)+1e-6)
        refs.append((probs.unsqueeze(-1)*z.double()).sum(1))
        dense.append((a.to('mps'),z.to('mps'),bias[:,None].to('mps') if alibi else None))
    ref=torch.stack(refs)
    query=q.to('mps')
    out=torch.empty_like(query)
    sizes=torch.tensor(lengths,dtype=torch.int32,device='mps')
    blocks=table.to('mps')
    positions=slopes.to('mps') if alibi else None
    if not alibi and d==128:
        for r,(a,z,_) in enumerate(dense):
            for clone in ('plain','reshape','contig','mask','float'):
                torch.mps.synchronize()
                q=query[r:r+1,:,None].clone()
                aa,zz=(a[None].contiguous().clone(),z[None].contiguous().clone()) if clone else (a[None],z[None])
                if clone=='reshape':
                    q=q.reshape(-1).view(1,-1,1,d)
                    aa=aa.reshape(-1).view(1,head,-1,d)
                    zz=zz.reshape(-1).view(1,head,-1,d)
                if clone=='contig':
                    q,aa,zz=(t.clone(memory_format=torch.contiguous_format) for t in (q,aa,zz))
                if clone=='float':
                    q,aa,zz=q.float(),aa.float(),zz.float()
                x=torch.nn.functional.scaled_dot_product_attention(q,aa,zz,attn_mask=torch.ones(1,size,device=q.device,dtype=torch.bool) if clone=="mask" else None)[0,:,0]
                err=float((x.cpu().double()-ref[r]).norm()/ref[r].norm())
                rows.append(dict(dtype=str(dtype),variant=clone,error=err))

if __name__=='__main__':
    mode=sys.argv[1]
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    rows=[]
    if mode=='native':
        scope=nullcontext()
    else:
        import metalport
        scope=metalport.enable('mps',root=DEST,placement=mode,external_sdpa=True)
    with torch.inference_mode(),scope as ctx:
        gen=torch.Generator().manual_seed(761)
        for dtype in (torch.float32,torch.float16,torch.bfloat16):
            for spec in [(8,32,1,1,[1,8,9]),(16,64,2,7,[17,127]),(32,128,4,4,[1027])]:
                for alibi in (False,True):
                    case(rows,dtype,*spec,alibi,gen)
        result=dict(rows=rows,mode=mode,device='mps',fallback='0',calls=dict(ctx.counts) if ctx else {})
        print(mode,[round(r['error'],6) for r in rows])
        (OUT/f'interleaved-{mode}.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
