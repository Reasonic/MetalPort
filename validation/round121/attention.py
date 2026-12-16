import json
import sys
from statistics import median
from time import perf_counter
import torch
import metalport
from metalport.compiler import use_compiler,compile_attention
from kernels import HERE, OUT, rejected


def score(s,b,h,q,k):
    return s + (h+1)*.003*(k-q) + .1*torch.sin(s)


def visible(b,h,q,k):
    return (q!=2) & ((k%11==b) | ((q>=k) & (q-k<32)))


def main():
    sys.path.insert(0,str(HERE))
    rows=[]
    torch.set_num_threads(4)
    gen=torch.Generator().manual_seed(121)
    with use_compiler(),metalport.enable('mps',root=HERE) as active:
        import flex121
        fn=compile_attention(score,visible)
        for dtype in (torch.float32,torch.float16,torch.bfloat16):
            for m,n,d,dv in ((1,33,32,17),(5,1025,64,128),(129,259,48,61),(3,4287,32,64)):
                q,k,v=[torch.randn(shape,generator=gen).to(dtype) for shape in
                       ((2,4,m,d),(2,2,n,d),(2,2,n,dv))]
                inputs=(q.to('mps'),k.transpose(1,2).contiguous().to('mps').transpose(1,2),v.to('mps'))
                b,h,i,j=[torch.arange(z,dtype=torch.int32).view(*(z if t==axis else 1 for t in range(4)))
                         for axis,z in enumerate((2,4,m,n))]
                s=q.float()@k.float().repeat_interleave(2,1).transpose(-1,-2)*d**-.5
                for op in ('flex','combined'):
                    if op=='flex':
                        f=flex121.run
                        z=flex121.penalty(s,b,h,i,j)
                    else:
                        mask=j%7!=4
                        z=score(s,b,h,i,j).masked_fill(~(visible(b,h,i,j)&mask),-torch.inf)
                        device_mask=mask.to('mps')
                        f=lambda *args:fn(*args,mask=device_mask)
                    gold=torch.nan_to_num(z.softmax(-1))@v.float().repeat_interleave(2,1)
                    times=[]
                    for _ in range(4):
                        torch.mps.synchronize()
                        t=perf_counter()
                        out=f(*inputs)
                        torch.mps.synchronize()
                        times.append((perf_counter()-t)*1000)
                    result=out.cpu().float()
                    err=(result-gold).norm()/gold.norm()
                    assert torch.isfinite(result).all() and err<({torch.float32:4e-6,torch.float16:.001,torch.bfloat16:.006}[dtype]),(dtype,op,m,n,err)
                    if m>2 and op=='combined':
                        assert result[:,:,2].count_nonzero()==0
                    rows.append(dict(dtype=str(dtype),op=op,m=m,n=n,d=d,dv=dv,l2=float(err),ms=times,median=median(times[1:])))
        rejected(lambda:compile_attention(lambda s,b,h,q,k:s if q>k else -s),'trace')
        rejected(lambda:compile_attention(lambda s,b,h,q,k:torch.floor(s)),'opcode')
        print(active.counts,max(r['l2'] for r in rows))
        assert active.counts['compiler/fx_attention']==96
        (OUT/'attention.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
