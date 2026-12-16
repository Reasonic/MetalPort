import json
import sys
import torch
import metalport
from metalport.compiler import use_compiler
from warp import HERE, OUT, reject


@torch.inference_mode()
def main(mode):
    sys.path.insert(0,str(HERE))
    rows=[]
    with use_compiler(),metalport.enable('mps',root=HERE,placement=mode) as state:
        import paired123, project123
        fn=paired123.ops.split_features
        for n in (1,127,129,65539):
            for dtype in (torch.float16,torch.float32):
                x=torch.linspace(-2,3,n).to(dtype)
                xx=x.to('mps')
                a,b=fn(xx,1.125)
                assert torch.equal(x,xx.cpu())
                gold=x.float().square().sub(1).flip(0).to(dtype)
                assert torch.equal(a.cpu(),(x.float()*1.125).to(dtype))
                assert torch.equal(b.cpu(),gold)
                assert torch.equal(project123.ops.apply(xx).cpu(),(x.float()*.125+1).to(dtype))
                rows.append(dict(n=n,dtype=str(dtype),exact=True))
        errors=[reject(lambda:fn(xx.int(),1.125)),reject(lambda:fn(xx[::2],1.125))]
        assert state.counts['compiler/llvm_metal']==16
        print(state.counts,errors)
        (OUT/('dispatch-'+mode+'.json')).write_text(json.dumps(dict(rows=rows,errors=errors,calls=state.counts),indent=2)+'\n')


if __name__=='__main__':
    main(sys.argv[1])
