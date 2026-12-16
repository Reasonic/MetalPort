import json
import sys
import torch
from torch.nn.attention.flex_attention import create_block_mask,flex_attention,AuxRequest
from metalport.compiler import use_compiler
import metalport
from cuda122 import HERE,OUT,rejected


def main():
    sys.path.insert(0,str(HERE))
    torch.set_num_threads(4)
    gen=torch.Generator().manual_seed(731)
    rows=[]
    with torch.inference_mode():
        import importlib
        for m,n in ((17,79),(65,127),(137,301)):
            doc=torch.arange(n,dtype=torch.int32)[None,:].expand(2,-1).clone()
            doc[0]//=72
            doc[1]//=43
            slopes=torch.linspace(.001,.03,4)
            q,k,v=[torch.randn(shape,generator=gen) for shape in ((2,4,m,32),(2,2,n,32),(2,2,n,32))]
            def within(b,h,i,j):
                return (i>0)&(doc[b,i]==doc[b,j])&(i>=j)
            def penalty(s,b,h,i,j):
                return s+slopes[h]*(j-i)
            mask=create_block_mask(within,2,None,m,n,device='cpu',BLOCK_SIZE=(16,32))
            score=q@k.repeat_interleave(2,1).transpose(-2,-1)*32**-.5
            i=torch.arange(m)[:,None]
            j=torch.arange(n)
            z=score+(j-i)*slopes[:,None,None]
            z=z.masked_fill(~within(torch.arange(2)[:,None,None,None],0,i,j),-torch.inf)
            gold=torch.nan_to_num(z.softmax(-1))@v.repeat_interleave(2,1)
            ref_lse,ref_max=z.logsumexp(-1),z.amax(-1)
            cpu,aux=flex_attention(q,k,v,score_mod=penalty,block_mask=mask,enable_gqa=True,
                                   return_aux=AuxRequest(lse=True))
            torch.testing.assert_close(cpu,gold,rtol=2e-5,atol=2e-6)
            torch.testing.assert_close(aux.lse,ref_lse,rtol=2e-5,atol=2e-6)
            for dtype in (torch.float32,torch.float16,torch.bfloat16):
                args=[t.to(device='mps',dtype=dtype) for t in (q,k,v)]
                with use_compiler(),metalport.enable('mps',root=HERE) as active:
                    api=importlib.import_module('flex122')
                    out,stats=api.run(*args,slopes.to('mps'),doc.to('mps'))
                    assert active.counts['compiler/block_mask']==active.counts['compiler/fx_attention']==1
                actual=out.float().cpu()
                err=float((actual-gold).norm()/gold.norm())
                assert err<{torch.float32:2e-6,torch.float16:.002,torch.bfloat16:.012}[dtype],err
                errors=[]
                for a,b in ((stats.lse.cpu(),ref_lse),(stats.max_scores.cpu(),ref_max)):
                    assert torch.equal(a.isneginf(),b.isneginf())
                    errors.append(float((a-b)[b.isfinite()].abs().max()))
                assert max(errors)<{torch.float32:4e-6,torch.float16:.006,torch.bfloat16:.04}[dtype],errors
                assert actual[:,:,0].count_nonzero()==0
                rows.append(dict(m=m,n=n,dtype=str(dtype),l2=err,lse=errors[0],peak=errors[1]))
                print(rows[-1],flush=True)
        from metalport.compiler.attention import flex_attention as compiled
        q,k,v=args
        mask.kv_indices[0,0,0,0]=10000
        rejected(lambda:compiled(q,k,v,block_mask=mask,enable_gqa=True),'bounds')
        tiny=torch.ones(2,device='mps')
        rejected(lambda:compiled(q,k,v,score_mod=lambda s,b,h,i,j:s+tiny[h],enable_gqa=True),'index')
        out,lse=compiled(q,k,v,return_lse=True,enable_gqa=True)
        assert lse.shape==q.shape[:-1] and lse.isfinite().all()
    (OUT/'flex.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
