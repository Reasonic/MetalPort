"""Import a single unchanged JIT module with seven possible specializations."""
import json
import sys
import torch
import metalport
from metalport.compiler import use_compiler
from cuda122 import HERE, OUT, rejected


@torch.inference_mode()
def main():
    sys.path.insert(0,str(HERE))
    programs=json.loads(open(sys.argv[1],'rb').read())
    gen=torch.Generator().manual_seed(176)
    with use_compiler(*programs), metalport.enable('mps',root=HERE) as active:
        import block122
        for w in (2,4,8):
            x=torch.randn(23,32*w-1,generator=gen)
            y=torch.empty(23,device='mps')
            block122.stats[(23,)](x.to('mps'),y,x.size(1),B=w*32,num_warps=w)
            torch.testing.assert_close(y.cpu(),x.square().sum(1))
        for m,w in ((16,1),(32,4)):
            for op,n in ((block122.block_product,1),(block122.batched_product,23)):
                a,b=torch.randn(2,n,m,m,generator=gen).half()
                c=torch.empty(n,m,m,device='mps')
                op[lambda meta:(n,)](a.to('mps'),b.to('mps'),c,M=m,num_warps=w)
                assert torch.equal(c.cpu(),a.float()@b.float())
        prev=c.clone()
        rejected(lambda:op[(n,)](a.to('mps'),b.to('mps'),c,M=16,num_warps=4),'specialization')
        assert torch.equal(prev,c)
        assert active.counts['compiler/llvm_metal']==7
        (OUT/'bundle.json').write_text(json.dumps(active.counts,indent=2)+'\n')
        print(active.counts)


if __name__=='__main__':
    main()
