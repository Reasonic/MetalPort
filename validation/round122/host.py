"""Unchanged public example modules plus separate CUDA device translation units."""
import hashlib
import json
import sys
import torch
import metalport
from metalport.compiler import use_compiler
from metalport.compiler.extension import resolve
if __package__:
    from .cuda122 import OUT,rejected
else:
    from cuda122 import OUT,rejected

CPP='torch::Tensor apply(torch::Tensor x);'
DEVICE='__device__ float activate(float x){return x*x-.125f;}'
HOST="""
__device__ float activate(float x);
__global__ void transform(float *y,const float *x,int n){
    unsigned i=blockDim.x*blockIdx.x+threadIdx.x;
    if(i<n) y[i]=activate(x[i]);
}
torch::Tensor apply(torch::Tensor x){
    auto y=torch::empty_like(x);
    int n=x.numel();
    transform<<<(n+63)/64,64>>>(y.data_ptr<float>(),x.data_ptr<float>(),n);
    return y;
}
"""


def main():
    root=OUT.parents[1]/'.cache/round112/upstream'
    sys.path.insert(0,str(root))
    hashes=[hashlib.sha256((root/('model_new_ex_'+file+'.py')).read_bytes()).hexdigest()
            for file in ('add','fuse_gelu')]
    assert hashes==['f734ea5631257ff53e85da892c8a1549cde75ec6f896f4922d458da269ddd9ca',
                    '7bbd5d3117a5b8574ccd9483aeb59eebee9aec7062b4d58aa55b12890c968922']
    rows=[]
    with use_compiler(),metalport.enable('mps',root=root) as active:
        import model_new_ex_add as add
        import model_new_ex_fuse_gelu as gelu
        linked=resolve(CPP,[HOST,DEVICE],['apply'],{})
        print(active.counts)
        for n in (1,17,65549):
            x=torch.linspace(-6,6,n)
            xg=x.to('mps')
            plus=add.ModelNew()(xg,xg)
            assert torch.equal(plus.cpu(),x+x)
            a=gelu.ModelNew()(xg)
            storage=torch.full((n+4,),-1.,device='mps')
            buf=storage[2:-2]
            assert gelu.fused_gelu.my_gelu_out(buf,xg) is buf
            assert torch.equal(a,buf) and (storage[:2]==-1).all() and (storage[-2:]==-1).all()
            gold=torch.nn.functional.gelu(x,approximate='tanh')
            torch.testing.assert_close(a.cpu(),gold,atol=2e-6,rtol=1e-6)
            assert torch.equal(linked.apply(xg).cpu(),x*x-.125)
            rows.append(dict(n=n,gelu_max=float((gold-a.cpu()).abs().max())))
        rejected(lambda:gelu.fused_gelu.my_gelu_out(xg,xg),'Aliased')
        assert torch.equal(xg.cpu(),x)
        rejected(lambda:resolve(CPP,[HOST,DEVICE,DEVICE],['apply'],{}),'linking')
        assert active.counts['compiler/llvm_metal']==12,active.counts
        print(rows)
        (OUT/'host.json').write_text(json.dumps(dict(rows=rows,hashes=hashes,calls=active.counts),indent=2)+'\n')


if __name__=='__main__':
    main()
