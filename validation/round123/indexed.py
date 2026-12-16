import torch
import json
from metalport.compiler import compile_attention
from metalport.runtime import session
from warp import OUT,reject


@torch.inference_mode()
def main():
    gen=torch.Generator().manual_seed(67)
    rows=[]
    with session('mps') as counts:
        for m,n in ((9,49),(97,267),(129,1033)):
            q,k,v=[torch.randn(shape,generator=gen) for shape in ((2,4,m,32),(2,2,n,32),(2,2,n,24))]
            table=torch.randint(-17,17,(31,),dtype=torch.int32,generator=gen)
            buckets=table.to('mps')
            docs=(torch.arange(n//8+1,dtype=torch.int32)//7).repeat(2,1)
            groups=docs.to('mps')
            for dt in (torch.float32,torch.float16,torch.bfloat16):
                bias=torch.randn(4,17,generator=gen).to(dt)
                resident=bias.to('mps')
                def score(s,b,h,i,j):
                    return s+resident[h,buckets[((j-i)//3)%31]]
                def mask(b,h,i,j):
                    return (groups[b,i//8]==groups[b,j//8]) & (i>0)
                op=compile_attention(score,mask)
                i=torch.arange(m)[:,None]
                j=torch.arange(n)
                valid=(docs[:,i//8]==docs[:,None,j//8])&(i>0)
                ix=table[((j-i)//3)%31].long()
                x,y,z=[t.to(dt) for t in (q,k,v)]
                ref=x.float()@y.float().repeat_interleave(2,1).transpose(2,3)*32**-.5
                ref=(ref+bias.float()[:,ix]).masked_fill(~valid[:,None],-torch.inf)
                gold=torch.nan_to_num(ref.softmax(-1))@z.float().repeat_interleave(2,1)
                args=[t.to('mps') for t in (x,y,z)]
                out,stats=op(*args,aux=True)
                err=float((out.float().cpu()-gold).norm()/gold.norm())
                assert err<{torch.float32:4e-6,torch.float16:.001,torch.bfloat16:.008}[dt],err
                assert out[:,:,0].count_nonzero()==0 and stats[:,:,0].isneginf().all()
                print(m,n,dt,err,flush=True)
                rows.append(dict(m=m,n=n,dtype=str(dt),l2=err))
            buckets.fill_(17)
            assert 'bounds' in reject(lambda:op(*args))
            buckets.fill_(-18)
            assert 'bounds' in reject(lambda:op(*args))
            buckets.copy_(table)
            assert torch.equal(op(*args),out)
        assert counts['compiler/indexed_attention']==12
        (OUT/'indexed.json').write_text(json.dumps(dict(rows=rows,rejected=6),indent=2)+'\n')


if __name__=='__main__':
    main()
