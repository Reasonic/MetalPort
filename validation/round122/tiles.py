import json
import sys
from pathlib import Path
import torch
from metalport.compiler import TritonKernel
from cuda122 import OUT,rejected


@torch.inference_mode()
def main():
    gen=torch.Generator().manual_seed(182)
    rows=[]
    programs=json.loads(Path(sys.argv[1]).read_bytes())[:5]
    for program in programs:
        op=TritonKernel(program)
        w=program['warps']
        m=program['constants'].get('M')
        for n in ((1,32*w-3,32*w) if m is None else (0,1,2)):
            if not m:
                x=torch.randn(67,n,generator=gen)
                out=torch.empty(67,device='mps')
                gold=x.square().sum(1)
                op[(67,)](x.to('mps'),out,n,B=32*w,num_warps=w)
            else:
                a,b=torch.randn(2,m,m,generator=gen).half()
                if n==0:
                    a=torch.eye(m).half()
                if n==1:
                    b=torch.eye(m).half()
                gold=a.float()@b.float()
                out=torch.empty_like(gold,device='mps')
                op[(1,)](a.to('mps'),b.to('mps'),out,M=m,num_warps=w)
            actual=out.cpu()
            err=float((actual-gold).abs().max())
            print(program['name'],w,n,err,flush=True)
            torch.testing.assert_close(actual,gold,atol=3e-6,rtol=2e-6)
            rows.append(dict(name=program['name'],warps=w,n=n,m=m,shared=program['shared'],max_abs=err))
    bad=TritonKernel(dict(programs[-1],shared=16))
    prev=out.clone()
    rejected(lambda:bad[(1,)](a.to('mps'),b.to('mps'),out,M=m,num_warps=w),'bounds')
    assert torch.equal(out,prev)
    (OUT/'tiles.json').write_text(json.dumps(rows,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
