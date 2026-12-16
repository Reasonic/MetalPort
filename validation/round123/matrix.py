import sys
import json
from pathlib import Path
import torch
import metalport
from metalport.compiler import use_compiler
from metalport.runtime import session
from metalport.metal_candidates import MetalChoices
from warp import HERE, OUT, reject


@torch.inference_mode()
def main():
    sys.path.insert(0,str(HERE))
    programs=json.loads(Path(sys.argv[1]).read_bytes())
    gen=torch.Generator().manual_seed(634)
    rows=[]
    with use_compiler(*programs),metalport.enable('mps',root=HERE):
        import block123
        choices=MetalChoices()
        with session('mps',choices=choices) as counts:
            for p in programs:
                k,n,t=[p['constants'][v] for v in ('K','N','T')]
                dtype={'*bf16':torch.bfloat16,'*fp16':torch.float16}[p['args'][0][1]]
                for m in (2*t,17*t):
                    a=torch.randn(m,k,generator=gen).to(dtype)
                    b=torch.randn(k,n,generator=gen).to(dtype)
                    if dtype==torch.bfloat16:
                        a[:,0]*=2**30
                        b[0,:]*=2**-30
                    gold=a.float()@b.float()
                    out=torch.empty(m,n,device='mps')
                    x,w=a.to('mps'),b.to('mps')
                    for _ in range(2):
                        block123.matmul[(m//t,n//t)](x,w,out,K=k,N=n,T=t,num_warps=p['warps'])
                        torch.testing.assert_close(out.cpu(),gold,atol=1e-5,rtol=1e-5)
                    r=dict(m=m,n=n,k=k,dtype=str(dtype),max_abs=float((out.cpu()-gold).abs().max()))
                    print(r,flush=True)
                    rows.append(r)
            orig=out.clone()
            reject(lambda:block123.matmul[(m//t,n//t)](x,w.bfloat16(),out,K=k,N=n,T=t))
            assert torch.equal(orig,out)
            print(counts,[(r['dtype'],r.get('exact'),r['selected'],r.get('rejected','')[:65]) for r in choices.reports])
            assert counts['compiler/llvm_metal']==32
            (OUT/'matrix.json').write_text(json.dumps(dict(rows=rows,counts=counts,reports=choices.reports),indent=2)+'\n')


if __name__=='__main__':
    main()
