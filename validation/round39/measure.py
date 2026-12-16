"""W8A8 operator tests, synchronized after dispatch. Use paired on-device inputs."""
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter
import torch
from safetensors import safe_open
from metalport import fp8,enable

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'outputs/round39'


def quant(x,fmt):
    s=x.abs().amax(-1,keepdim=True).clamp_min(1e-6)/torch.finfo(fmt).max
    return (x/s).to(fmt),s


def measure(name,w,n,fmt,kind):
    import backend
    x=torch.randn(n,w.size(1),generator=torch.Generator().manual_seed(108))
    if kind=='row':
        a,s=quant(x,fmt)
        b,t=quant(w,fmt)
        t=t.T.contiguous()
        target=(a.float()@b.float().T)*s*t
        op=backend.project
    else:
        k=w.size(1)//128
        a,s=quant(x.view(n,k,128),fmt)
        a,s=a.view_as(x),s.squeeze(-1)
        tiled=w.reshape(-1,128,k,128)
        t=tiled.abs().amax((1,3)).clamp_min(1e-6)/448
        b=(tiled/t[:,None,:,None]).view_as(w).to(fmt)
        target=torch.zeros(n,w.size(0))
        for i in range(k):
            sl=slice(i*128,i*128+128)
            target+=(a.float()[:,sl]@b.float()[:,sl].T)*s[:,i,None]*t[:,i].repeat_interleave(128)
        op=lambda a,b,s,t: fp8.fp8_gemm(a,s,b,t)
    ref=x@w.T
    def upload(q):
        return q.view(torch.uint8).to('mps').view(q.dtype)
    a,b,s,t=upload(a),upload(b),s.to('mps'),t.to('mps')
    x,w=x.to('mps'),w.to('mps')
    actions=[lambda: x@w.T,lambda: op(a,b,s,t)]
    times=[[],[]]
    sync=torch.mps.synchronize
    for i in range(9):
        for j in (i%2,1-i%2):
            sync()
            start=perf_counter()
            out=actions[j]()
            sync()
            ms=(perf_counter()-start)*1000
            assert out.is_mps and out.dtype==torch.float32
            if i:
                times[j].append(ms)
            host=out.cpu()
            torch.testing.assert_close(host,target if j else ref,atol=1e-4,rtol=1e-4)
            if j:
                error=(host-target).abs().max().item()
                rel=((host-ref).norm()/ref.norm()).item()
            del out
    # Account for the two decoded operands that coexist in scaled_mm.
    size=lambda *ts:sum(q.numel()*q.element_size() for q in ts)
    return dict(model=name,shape=[n,w.size(1),w.size(0)],format=str(fmt),layout=kind,
        dense_inputs_bytes=size(x,w),packed_inputs_bytes=size(a,b,s,t),output_bytes=size(ref),
        decoded_operands_bytes=size(x,w),ms=times,median_ms=list(map(median,times)),
        max_abs_vs_cpu_quantized=error,relative_l2_vs_dense=rel)


def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    r=dict(mode=mode,device='mps',fallback='0',rows=[])
    data=json.loads((ROOT/'evidence/round22/results.json').read_bytes())['attention']
    with enable('mps',root=HERE,placement=mode) as active:
        for name,key in [('qwen','model.layers.0.self_attn.q_proj.weight'),
                         ('minilm','encoder.layer.0.attention.self.query.weight')]:
            src=ROOT/'.cache/ports'/name/'model.safetensors'
            with src.open('rb') as f:
                assert hashlib.file_digest(f,'sha256').hexdigest()==data['flash-'+name+'-source']['sha256'][src.name]
            with safe_open(src,framework='pt') as f:
                w=f.get_tensor(key).float()
            for n in (1,256):
                for kind,fmt in [('row',torch.float8_e4m3fn),('row',torch.float8_e5m2),('block',torch.float8_e4m3fn)]:
                    r['rows'].append(measure(name,w,n,fmt,kind))
        r['calls']=dict(active.counts)
        assert r['calls']['fp8.scaled_mm/emulated']==72 and r['calls']['fp8.gemm/block_fp32']==36
    (OUT/(mode+'.json')).write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
    print(mode,r['calls'])


if __name__=='__main__':
    run(sys.argv[1])
