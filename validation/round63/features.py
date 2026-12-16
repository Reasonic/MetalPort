"""RMS normalization transfer with pretrained query and embedding features."""
from pathlib import Path
import hashlib
import json
import os
import sys
from time import perf_counter
from statistics import median

import torch
import metalport
from safetensors import safe_open
from measure import ROOT,BASE,OUT,DIR,tree
import numpy as np

HELD='''extern "C" __global__ void partial_norm(const float *values, float *dest) {
    extern __shared__ float part[];
    const int lane=threadIdx.x;
    const int index=blockDim.x*blockIdx.x+lane;
    part[lane]=values[index]*values[index];
    __syncthreads();
    for (int s=blockDim.x/2; s>0; s>>=1) {
        if (lane<s) { part[lane]=part[lane]+part[s+lane]; }
        __syncthreads();
    }
    if (lane==0) dest[blockIdx.x]=part[0];
}'''


def run(mode):
    old=mode=='before'
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    assert Path(metalport.__file__).resolve().parent==(BASE/'before' if old else ROOT)/'metalport'
    DIR.mkdir(exist_ok=True)
    src=DIR/'norm63.py'
    src.write_text(f'import cupy as cp\nfn=cp.RawKernel({HELD!r},"partial_norm")\n')
    from metalport.compat import prepare
    review=prepare(src)['review_count']
    if old:
        assert review
        return dict(review=review)
    assert not review
    sys.path.insert(0,str(DIR))
    qwen=json.loads((ROOT/'evidence/round22/results.json').read_bytes())['attention']['flash-qwen-source']['sha256']['model.safetensors']
    fast='b01c847916349edb53f93338142b78077277140a8247332e354bcf6a00840b49'
    models=[('fastwan','diffusion_pytorch_model.safetensors',fast,'blocks.0.attn1.norm_q.weight'),
            ('qwen','model.safetensors',qwen,'model.layers.0.input_layernorm.weight')]
    rows=[]
    sync=torch.mps.synchronize
    with metalport.enable('mps',root=DIR,placement=mode) as active:
        import norm63
        cp=norm63.cp
        for name,file,digest,key in models:
            p=ROOT/'.cache/ports'/name/file
            with p.open('rb') as f:
                assert hashlib.file_digest(f,'sha256').hexdigest()==digest
            with safe_open(p,framework='pt') as f:
                w=f.get_tensor(key).float()
                width=w.numel()
                generator=torch.Generator().manual_seed(108)
                if name=='fastwan':
                    a=f.get_tensor('blocks.0.attn1.to_q.weight').float()
                    b=f.get_tensor('blocks.0.attn1.to_q.bias').float()
                    host=torch.randn(1027,width,generator=generator)@a.T+b
                else:
                    host=f.get_slice('model.embed_tokens.weight')[:1027].float()
            tile=256 if width%256==0 else 128
            assert width%tile==0
            for n in (7,1027):
                cpu=host[:n].contiguous()
                x=cpu.to('mps')
                weight=w.to('mps')
                groups=x.numel()//tile
                # Same resident input on every call. Only the reduction is translated.
                wrapped=cp.ndarray(x)
                dest=cp.empty((n,width//tile),dtype=cp.float32)
                partial=dest._value
                def compiled():
                    norm63.fn((groups,),(tile,),(wrapped,dest),shared_mem=4*tile)
                    factor=torch.rsqrt(partial.sum(1,keepdim=True)/width+1.e-6)
                    return x*factor*weight
                def native():
                    return torch.nn.functional.rms_norm(x,(width,),weight,eps=1.e-6)
                double=cpu.double()
                ref=double*torch.rsqrt(double.square().mean(1,keepdim=True)+1.e-6)*w.double()
                tree_ref=tree((cpu.numpy()**2).flatten(),tile,np.add)
                ms=[[],[]]
                first=[]
                errors=[None,None]
                for i in range(9):
                    for j in (i%2,1-i%2):
                        sync()
                        t=perf_counter()
                        out=compiled() if j else native()
                        sync()
                        elapsed=(perf_counter()-t)*1000
                        (ms[j] if i else first).append(elapsed)
                        assert out.is_mps and out.dtype==torch.float32
                        if i in (0,8):
                            if j:
                                np.testing.assert_array_equal(partial.cpu().numpy().flatten(),tree_ref)
                            diff=out.cpu().double()-ref
                            rel=float(diff.norm()/ref.norm())
                            assert rel<1e-5 and diff.isfinite().all()
                            errors[j]=dict(max_abs=float(diff.abs().max()),relative_l2=rel)
                rows.append(dict(model=name,tile=tile,layer=key,weight_sha256=digest,shape=list(x.shape),
                                 tree_exact=True,ms=ms,median_ms=list(map(median,ms)),first_ms=first,errors=errors))
                print(mode,name,n,rows[-1]['median_ms'],errors[1],flush=True)
        return dict(device='mps',mode=mode,fallback='0',rows=rows,calls=dict(active.counts))


if __name__=='__main__':
    mode=sys.argv[1]
    (OUT/('features-'+mode+'.json')).write_text(json.dumps(run(mode),indent=2,allow_nan=False)+'\n')
