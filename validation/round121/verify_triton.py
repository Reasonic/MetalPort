"""Load exports from export.py, execute the intact caller under the project loader."""
import json
from pathlib import Path
import sys
import torch
import metalport
from metalport.compiler import use_compiler
from kernels import HERE, OUT, rejected


def main():
    automatic=sys.argv[1]=='--jit'
    programs=[] if automatic else json.loads(Path(sys.argv[1]).read_text())
    sys.path.insert(0,str(HERE))
    rows=[]
    with use_compiler(*programs,triton_command=sys.argv[2:] if automatic else None), metalport.enable('mps',root=HERE) as active:
        import triton121
        gen=torch.Generator().manual_seed(998)
        for shape in ((1,1),(13,17),(1011,32)):
            x,y=torch.randn(2,*shape,generator=gen)
            for steps in (0,1,13):
                z,out=triton121.run(x.to('mps'),y.to('mps'),steps)
                ref=x
                for _ in range(steps):
                    ref=torch.where(ref>y,ref*.5+y,ref-y*.25)
                gold=ref.square().sum(1)
                torch.testing.assert_close(z.cpu(),ref,rtol=0,atol=0)
                torch.testing.assert_close(out.cpu(),gold,rtol=2e-6,atol=1e-6)
                rows.append(dict(shape=shape,steps=steps,max_abs=float((gold-out.cpu()).abs().max())))
        if not automatic:
            rejected(lambda:triton121.row_sum[(1,)](z,out,1,BLOCK=16),'constexpr')
            rejected(lambda:triton121.row_sum[(1,)](z,out,1,BLOCK=32,num_warps=4),'specialization')
        assert active.counts['compiler/llvm_metal']==18,active.counts
        print(active.counts)
        import hashlib
        digest=hashlib.sha256((HERE/'triton121.py').read_bytes()).hexdigest()
        if not automatic:
            assert digest==programs[0]['digest']
        (OUT/('jit.json' if automatic else 'triton.json')).write_text(json.dumps(dict(rows=rows,counts=active.counts,
            upstream='3.5.1',source=digest),indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    main()
