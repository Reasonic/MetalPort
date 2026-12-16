"""Pinned operator calls on shuffled physical pages and ragged decode batches."""
import json
import os
import sys
from statistics import median
from time import perf_counter

import torch
import metalport
from extract import DEST,OUT,extract


def case(ops,dtype,b,d,h,group,lengths,alibi,gen):
    print(dtype,b,d,alibi,flush=True)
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
    packed=torch.full((2,count,b,h,d),-7,dtype=dtype,device='mps')
    regular=packed.clone()
    p=16//dtype.itemsize
    kc=regular[0].view(count,h,d//p,b,p)
    vc=regular[1].view(count,h,d,b)
    device_k,device_v=k.to('mps'),v.to('mps')
    unit=torch.tensor(1.,device='mps')
    indices=torch.tensor(slots+[-1],device='mps')
    ops.reshape_and_cache(device_k,device_v,kc,vc,indices,'auto',unit,unit)
    ops.reshape_and_cache_flash(device_k,device_v,packed[0],packed[1],indices,'auto',unit,unit)
    assert torch.equal(packed.cpu().view_as(gold),gold)
    assert torch.equal(kc.cpu().permute(0,3,1,2,4).reshape(-1,h,d),gold[0])
    assert torch.equal(vc.cpu().permute(0,3,1,2).reshape(-1,h,d),gold[1])
    slopes=torch.linspace(.001,.1,head) if alibi else None
    refs=[]
    stats=[]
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
        partitions=[]
        for j,s in enumerate(logits.split(512,-1)):
            m=s.amax(-1,keepdim=True)
            part=(s-m).exp()
            total=part.sum(-1,keepdim=True)
            probs_local=(part/(total+1e-6)).to(dtype).double()
            local=(probs_local.unsqueeze(-1)*z[:,j*512:(j+1)*512].double()).sum(1)
            partitions.append((total[:,0],m[:,0],local))
        stats.append(partitions)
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
    parts=(max(lengths)+511)//512
    sums=torch.full((n,head,parts),-91.,device='mps')
    peaks=torch.full_like(sums,-91.)
    tmp=torch.full((n,head,parts,d),-91.,device='mps',dtype=dtype)
    samples=[[],[]]
    errors=[0.,0.]
    for i in range(6):
        for j in (i%2,1-i%2):
            out.fill_(float('nan'))
            torch.mps.synchronize()
            t=perf_counter()
            if j:
                ops.paged_attention_v2(out,sums,peaks,tmp,query,kc,vc,h,d**-.5,blocks,sizes,b,max(lengths),positions,'auto',unit,unit)
            else:
                values=[]
                for r,(a,z,mask) in enumerate(dense):
                    score=torch.bmm(query[r,:,None].float(),a.float().transpose(1,2))*d**-.5
                    if mask is not None:
                        score=score+mask
                    values.append(torch.bmm(score.softmax(-1),z.float()).squeeze(1))
                out.copy_(torch.stack(values))
            torch.mps.synchronize()
            samples[j].append(1000*(perf_counter()-t))
            assert out.is_mps
            error=float((out.cpu().double()-ref).norm()/ref.norm())
            assert error<({torch.float32:1e-5,torch.float16:.002,torch.bfloat16:.013}[dtype]),(dtype,j,error)
            errors[j]=max(errors[j],error)
    assert all(t.is_mps for t in (sums,peaks,tmp))
    for i,row in enumerate(stats):
        for slot,tensor in enumerate((sums,peaks,tmp)):
            item=tensor[i].cpu().double()
            assert (item[:,len(row):]==-91.).all()
            ref=torch.stack([p[slot] for p in row],dim=1)
            tol=1e-5 if slot!=2 or dtype==torch.float32 else (.002 if dtype==torch.float16 else .015)
            err=float((item[:,:len(row)]-ref).norm()/ref.norm().clamp_min(1e-8))
            assert err<tol,(err,slot,dtype)
    return dict(scratch_checked=True,dtype=str(dtype),block=b,dim=d,kv_heads=h,group=group,lengths=lengths,alibi=alibi,
                cache_exact=True,relative_l2=errors,median_ms=[median(t[1:]) for t in samples],
                first_ms=[t[0] for t in samples],warm_ms=[t[1:] for t in samples])


def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    digest=extract()
    sys.path.insert(0,str(DEST))
    rows=[]
    gen=torch.Generator().manual_seed(761)
    with metalport.enable('mps',root=DEST,placement=mode) as ctx:
        import partition75
        for dtype in (torch.float32,torch.float16,torch.bfloat16):
            for spec in [(8,32,1,1,[1,511,512,513]),(16,64,2,7,[17,1024,1025]),(32,128,2,4,[4099])]:
                for alibi in (False,True):
                    rows.append(case(partition75,dtype,*spec,alibi,gen))
        return dict(mode=mode,device='mps',fallback='0',sha256=digest,rows=rows,calls=dict(ctx.counts))


if __name__=='__main__':
    mode=sys.argv[1]
    if mode.startswith('staged-'):
        from unittest.mock import patch
        with patch('metalport.paged_ops._fused',return_value=False):
            result=run(mode.removeprefix('staged-'))
    else:
        result=run(mode)
    print(mode,result['calls'],flush=True)
    (OUT/(mode+'.json')).write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
