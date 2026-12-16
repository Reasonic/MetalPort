"""Compile installed vLLM kernels directly from the original vision module."""
import hashlib
import json
import sys
from pathlib import Path

import torch
from metalport.compiler import compile_triton, compile_attention
from metalport.runtime import session
from kernels import OUT


def run(path,cmd):
    square,normalize,rotate=[compile_triton(path,'_'+name+'_kernel',command=cmd)
                             for name in ('square','norm_scale','qk_rotary')]
    attention=compile_attention(lambda s,b,h,i,j:s-.003*abs(i-j),lambda b,h,i,j:j<=i)
    results=[]
    gen=torch.Generator().manual_seed(401)
    with session('mps') as counts:
        from itertools import product
        for dtype,n in product((torch.float32,torch.float16,torch.bfloat16),(3,32,199)):
            x=torch.randn(n,256,generator=gen).to(dtype)
            weight=torch.randn(256,generator=gen)
            xg=x.to('mps')
            y=torch.empty_like(xg,dtype=torch.float32)
            grid=((x.numel()+1023)//1024,)
            square[grid](xg,y,x.numel(),BLOCK=1024)
            assert torch.equal(y.cpu(),x.float().square())
            z=torch.empty_like(xg)
            normalize[grid](xg,weight.to('mps'),y.mean(1),z,x.numel(),256,1e-6,BLOCK=1024,enable_fp_fusion=False)
            ref=x.float()*torch.rsqrt(x.float().square().mean(1,keepdim=True)+1e-6)*weight
            tol={torch.float32:2e-6,torch.float16:0.00055,torch.bfloat16:0.004}[dtype]
            torch.testing.assert_close(z.cpu().float(),ref,rtol=tol,atol=1e-6)
            qkv=torch.randn(n,3,4,64,generator=gen).to(dtype)
            theta=torch.randn(n,1,32,generator=gen)
            c,s=theta.cos(),theta.sin()
            q,k=torch.empty(2,n,4,64,device='mps',dtype=dtype).unbind()
            rotate[((n*4*32+511)//512,)](qkv.to('mps'),c.to('mps'),s.to('mps'),q,k,n,4,64,768,
                                          BLOCK=512,enable_fp_fusion=False)
            def gold(t):
                a,b=t.float().chunk(2,-1)
                return torch.cat((a*c-b*s,b*c+a*s),-1).to(dtype)
            qr,kr=gold(qkv[:,0]),gold(qkv[:,1])
            torch.testing.assert_close(q.cpu(),qr,rtol=0,atol=0)
            torch.testing.assert_close(k.cpu(),kr,rtol=0,atol=0)
            v=qkv[:,2].contiguous()
            def layout(t):
                return t.transpose(0,1).unsqueeze(0)
            o=attention(layout(q),layout(k),layout(v.to('mps')))
            dist=torch.arange(n)[:,None]-torch.arange(n)
            scores=layout(qr.float())@layout(kr.float()).transpose(-2,-1)/8-.003*abs(dist)
            gold_out=scores.masked_fill(dist<0,-torch.inf).softmax(-1)@layout(v.float())
            l2=float((o.cpu().float()-gold_out).norm()/gold_out.norm())
            assert l2<tol,l2
            results.append(dict(n=n,dtype=str(dtype),attention_l2=l2,norm_max=float((z.cpu()-ref).abs().max()),
                                rotary_max=max(float((a.cpu()-b).abs().max()) for a,b in ((q,qr),(k,kr))),
                                attention_max=float((o.cpu()-gold_out).abs().max())))
            print(results[-1],flush=True)
        assert counts['compiler/llvm_metal']==27 and counts['compiler/fx_attention']==9
    (OUT/'vision.json').write_text(json.dumps(dict(source=hashlib.sha256(path.read_bytes()).hexdigest(),
        rows=results,counts=counts),indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2:])
