import torch
import sys
import json
from metalport.compiler import compile_triton
from warp import HERE,OUT


@torch.inference_mode()
def main(cmd,stages):
    kernel=compile_triton(HERE/'stream123.py','product',command=cmd)
    gen=torch.Generator().manual_seed(845)
    rows=[]
    for t,w in ((16,1),(32,4)):
        for dt in (torch.float16,torch.bfloat16):
            for m,k,n in ((1,5,3),(47,99,37),(127,257,241)):
                a=torch.randn(m,k,generator=gen).to(dt)
                b=torch.randn(k,n,generator=gen).to(dt)
                y=torch.empty(m,n,dtype=torch.float32,device='mps')
                kernel[((m+t-1)//t,(n+t-1)//t)](a.to('mps'),b.to('mps'),y,m,n,k,T=t,num_warps=w,num_stages=stages)
                ref=a.float()@b.float()
                err=float((y.cpu()-ref).norm()/ref.norm())
                print(t,w,dt,m,k,n,err,flush=True)
                assert err<1.e-6
                rows.append(dict(m=m,k=k,n=n,t=t,w=w,dtype=str(dt),l2=err))
    (OUT/f'dynamic-{stages}.json').write_text(json.dumps(rows,indent=2)+'\n')


if __name__=='__main__':
    for stages in (1,3):
        main(sys.argv[1:],stages)
