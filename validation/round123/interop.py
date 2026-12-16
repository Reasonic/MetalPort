import json
import sys
import torch
import metalport
import numpy as np
from metalport.compiler import use_compiler
from warp import HERE, OUT, reject


@torch.inference_mode()
def main(mode):
    sys.path.insert(0,str(HERE))
    rows=[]
    with use_compiler(),metalport.enable('mps',root=HERE,placement=mode) as state:
        import exchange123 as op
        cp=op.cp
        for n in (1,63,65,40003):
            x=torch.arange(n+6,dtype=torch.float32).to('mps')
            a=cp.from_dlpack(x)
            alias=torch.from_dlpack(a)
            assert x.untyped_storage().data_ptr()==alias.untyped_storage().data_ptr()
            alias.add_(2.)
            assert torch.equal(x.cpu(),torch.arange(n+6)+2.)
            cloned=torch.from_dlpack(cp.from_dlpack(x,copy=True))
            assert torch.equal(cloned,x) and x.untyped_storage().data_ptr()!=cloned.untyped_storage().data_ptr()
            z=op.apply(x[3:-3])
            assert torch.equal(z.cpu(),x[3:-3].cpu().flip(0)*3+1)
            rows.append(dict(n=n,exact=True,alias=True))
        prior=x.clone()
        failures=[reject(lambda:cp.from_dlpack(x.cpu())),
                  reject(lambda:cp.from_dlpack(x,device=1)),
                  reject(lambda:a[1:].__dlpack__()),
                  reject(lambda:a[::2].__dlpack__()),
                  reject(lambda:a.__dlpack__(stream=7)),
                  reject(lambda:op.run(((n+63)//64,),(64,),(a,cp.from_dlpack(alias),np.int32(n))))]
        assert 'alias' in failures[-1] and torch.equal(x,prior)
        assert torch.equal(torch.from_dlpack(a[1:].copy()),x[1:])
        assert not state.counts['cupy/from_host'] and not state.counts['cupy/to_host']
        print(state.counts,failures)
        (OUT/('interop-'+mode+'.json')).write_text(json.dumps(dict(rows=rows,errors=failures,calls=state.counts),indent=2)+'\n')


if __name__=='__main__':
    main(sys.argv[1])
