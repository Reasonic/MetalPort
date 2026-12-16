"""Held-out bias and transpose operator on two pretrained query projections."""
from pathlib import Path
import hashlib
import json
import os
from statistics import median
import sys
from time import perf_counter
import numpy as np
import torch
from safetensors import safe_open
import metalport
from measure import ROOT,BASE,OUT,DIR

KERNEL='''extern "C" __global__ void bias_transpose(const float *proj, const float *bias,
                                                float *out, int features, int tokens) {
    __shared__ float sm[16][16+1];
    const int t=blockIdx.y*blockDim.y+threadIdx.y;
    const int f=blockIdx.x*blockDim.x+threadIdx.x;
    if (t<tokens && f<features) sm[threadIdx.y][threadIdx.x]=proj[features*t+f]+bias[f];
    __syncthreads();
    int row=blockIdx.x*blockDim.y+threadIdx.y;
    int col=blockIdx.y*blockDim.x+threadIdx.x;
    if (row<features && col<tokens) out[col+tokens*row]=sm[threadIdx.x][threadIdx.y];
}'''


def run(mode):
    old=mode=='before'
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    assert metalport.__file__ and (BASE/'before' if old else ROOT)/'metalport/__init__.py'==Path(metalport.__file__).resolve()
    DIR.mkdir(exist_ok=True)
    path=DIR/'bt48.py'
    path.write_text(f'import cupy as cp\nfn=cp.RawKernel({KERNEL!r},"bias_transpose")\n')
    from metalport.compat import prepare
    review=prepare(path)['review_count']
    if old:
        assert review
        return dict(review=review)
    assert not review
    sys.path.insert(0,str(DIR))
    mini=json.loads((ROOT/'evidence/round22/results.json').read_bytes())['attention']['flash-minilm-source']['sha256']['model.safetensors']
    fast='b01c847916349edb53f93338142b78077277140a8247332e354bcf6a00840b49'
    models=[('minilm','model.safetensors',mini,'encoder.layer.0.attention.self.query',383),
            ('fastwan','diffusion_pytorch_model.safetensors',fast,'blocks.0.attn1.to_q',1027)]
    cases=[]
    with metalport.enable('mps',root=DIR,placement=mode) as active:
        import bt48
        cp=bt48.cp
        for name,file,digest,key,n in models:
            src=ROOT/'.cache/ports'/name/file
            with src.open('rb') as fp:
                assert hashlib.file_digest(fp,'sha256').hexdigest()==digest
            with safe_open(src,framework='pt') as f:
                w=f.get_tensor(key+'.weight').float()
                b=f.get_tensor(key+'.bias').float()
            x=torch.randn(n,w.size(1),generator=torch.Generator().manual_seed(108))
            control=(x@w.T+b).T
            projection=x.to('mps')@w.to('mps').T
            bias=b.to('mps')
            # Internal zero-copy bridge for this measurement only.
            width=w.size(0)
            dest=cp.empty((width,n),dtype=cp.float32)
            args=(cp.ndarray(projection),cp.ndarray(bias),dest,np.int32(width),np.int32(n))
            block=(16,16)
            grid=((width+15)//16,(n+15)//16)
            buf=dest._value
            first=[]
            ms=[[],[]]
            for i in range(9):
                for j in (i%2,1-i%2):
                    buf.fill_(float('nan'))
                    torch.mps.synchronize()
                    start=perf_counter()
                    if j:
                        bt48.fn(grid,block,args)
                    else:
                        torch.add(projection.T,bias[:,None],out=buf)
                    torch.mps.synchronize()
                    elapsed=1000*(perf_counter()-start)
                    (ms[j] if i else first).append(elapsed)
                    assert buf.is_mps
                    if i in (0,8):
                        actual=buf.cpu()
                        assert torch.equal(actual,(projection.cpu()+b).T)
            delta=actual-control
            rel=float(delta.norm()/control.norm())
            assert rel<1e-4
            cases.append(dict(name=name,weight_sha256=digest,layer=key,shape=list(projection.shape),
                              exact_epilogue=True,cpu_max_abs=float(delta.abs().max()),relative_l2=rel,
                              ms=ms,first_ms=first,median_ms=list(map(median,ms))))
            print(mode,name,rel,cases[-1]['median_ms'])
        return dict(mode=mode,device='mps',fallback='0',cases=cases,calls=dict(active.counts))


if __name__=='__main__':
    mode=sys.argv[1]
    (OUT/('features-'+mode+'.json')).write_text(json.dumps(run(mode),indent=2,allow_nan=False)+'\n')
