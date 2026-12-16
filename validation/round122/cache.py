"""Stage reordered page appends across a boundary and check independent cache contents."""
import json
import torch
from metalport.compiler import use_compiler
from metalport.runtime import session
from metalport.attention import flash_attn_with_kvcache
from cuda122 import OUT,rejected


def main():
    gen=torch.Generator().manual_seed(42)
    torch.set_num_threads(4)
    rows=[]
    with use_compiler(),session('mps') as counts:
        for dtype in (torch.float32,torch.float16,torch.bfloat16):
            for interleaved in (True,False):
                for paged in (True,False):
                    def rand(*shape):
                        return torch.randn(*shape,generator=gen).to(dtype)
                    q=rand(2,5,4,32)
                    k,v=rand(2,2,5,2,32)
                    kc,vc=rand(2,4,256,2,32) if paged else rand(2,2,512,2,32)
                    orig_k,orig_v=kc.clone(),vc.clone()
                    theta=torch.randn(512,8,generator=gen)
                    c,s=theta.cos(),theta.sin()
                    slopes=torch.rand(2,4,generator=gen)*.015
                    table=torch.tensor([[3,0],[2,1]],dtype=torch.int32)
                    sizes=[254,301]
                    gold=[]
                    lses=[]
                    for b,n in enumerate(sizes):
                        def rotate(t):
                            a=t[:,:,:16].float()
                            left,right=(a[...,::2],a[...,1::2]) if interleaved else a.chunk(2,-1)
                            trig=torch.complex(c[n:n+5,None],s[n:n+5,None])
                            z=torch.complex(left,right)*trig
                            prefix=torch.view_as_real(z).flatten(-2) if interleaved else torch.cat([z.real,z.imag],-1)
                            return torch.cat([prefix.to(dtype),t[...,16:]],-1)
                        qr,kr=rotate(q[b]),rotate(k[b])
                        for i in range(5):
                            idx=(table[b,(n+i)//256],(n+i)%256) if paged else (1-b,n+i)
                            kc[idx]=kr[i]
                            vc[idx]=v[b,i]
                        def read(t):
                            data=t[table[b].long()].flatten(0,1) if paged else t[1-b]
                            return data[:n+5].float().transpose(0,1).repeat_interleave(2,0)
                        dist=torch.arange(n+5)-(torch.arange(5)[:,None]+n)
                        score=qr.float().transpose(0,1)@read(kc).transpose(-2,-1)*32**-.5
                        score=(2.*torch.tanh(score/2)-slopes[b,:,None,None]*abs(dist))
                        score=score.masked_fill((dist>0)|(dist< -87),-torch.inf)
                        gold.append((score.softmax(-1)@read(vc)).transpose(0,1))
                        lses.append(score.logsumexp(-1))
                    args=[t.to('mps') for t in (q,orig_k,orig_v,k,v,c,s)]
                    opts=dict(cache_seqlens=torch.tensor(sizes,device='mps',dtype=torch.int32),
                              block_table=table.to('mps') if paged else None,
                              cache_batch_idx=None if paged else torch.tensor([1,0],device='mps',dtype=torch.int32),
                              causal=True,window_size=(87,-1),softcap=2.,rotary_interleaved=interleaved,
                              alibi_slopes=slopes.to('mps'),return_softmax_lse=True)
                    if paged:
                        invalid=dict(opts,block_table=torch.tensor([[3,0],[2,0]],dtype=torch.int32,device='mps'))
                        rejected(lambda:flash_attn_with_kvcache(*args,**invalid),'shared')
                        assert torch.equal(args[1].cpu(),orig_k) and torch.equal(args[2].cpu(),orig_v)
                    out,lse=flash_attn_with_kvcache(*args,**opts)
                    ref=torch.stack(gold)
                    err=float((out.cpu().float()-ref).norm()/ref.norm())
                    cache_err=float((args[1].cpu().float()-kc.float()).abs().max())
                    peak=float((lse.cpu()-torch.stack(lses)).abs().max())
                    print(dtype,paged,interleaved,err,cache_err,peak,flush=True)
                    assert torch.equal(args[2].cpu(),vc)
                    tol={torch.float32:3e-6,torch.float16:.001,torch.bfloat16:.006}[dtype]
                    assert err<tol and peak<tol*2 and cache_err<tol*2
                    rows.append(dict(dtype=str(dtype),paged=paged,interleaved=interleaved,l2=err,
                                     k_error=cache_err,lse_error=peak))
        assert counts['flash_attn_kvcache/compiled_lse']==12
        (OUT/'cache.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
