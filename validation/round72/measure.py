"""Check both original Triton bodies with a separate reference and synchronized timings."""
import json
import os
from statistics import median
import sys
from time import perf_counter

import torch
import metalport
from metalport.compat import prepare
from extract import DIR,OUT,ROOT,NAMES,extract


def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    path,info=extract()
    assert not prepare(path)['review_count']
    sys.path.insert(0,str(DIR))
    if mode in ('TorchDevice','mpsify'):
        sys.path.append(str(ROOT))
        from validation.round41.segment import competitor
        competitor(mode)
        try:
            import norm72
        except ModuleNotFoundError as exc:
            assert exc.name=='triton'
            return dict(stage='import',missing='triton')
        raise AssertionError('Matched timing required')
    sync=torch.mps.synchronize
    rows=[]
    with metalport.enable('mps',root=DIR,placement=mode) as ctx:
        t=perf_counter()
        import norm72
        setup=perf_counter()-t
        for offset,name in enumerate(NAMES):
            for dtype in (torch.float32,torch.bfloat16,torch.float16):
                for count,width in [(1,1),(3,67),(11,896),(257,4096)]:
                    g=torch.Generator().manual_seed(732)
                    host=torch.randn(count,width,generator=g).to(dtype)
                    weights=torch.randn(width,generator=g).to(dtype)
                    host[0,0]=0.
                    eps=1e-6
                    x,w=host.to('mps'),weights.to('mps')
                    y=torch.empty_like(x)
                    r=torch.empty(count,device='mps')
                    block=1<<(width-1).bit_length()
                    fn=getattr(norm72,name)
                    def translated():
                        fn[(count,)](y,x,w,r,width,width,1,1,width,eps,width%2==0,block,num_warps=4)
                        return y,r
                    def native():
                        v=x.float()
                        inv=torch.rsqrt(v.square().mean(1)+eps)
                        u=v*inv[:,None]
                        return ((u*(w.float()+1.)).to(dtype) if offset else u.to(dtype)*w),inv
                    v=host.double()
                    inv=(v.square().mean(1)+eps).rsqrt()
                    u=v*inv[:,None]
                    ref=(u*(weights.double()+1.)).to(dtype) if offset else u.to(dtype)*weights
                    stamps=[[],[]]
                    errors=[[0.,0.] for _ in stamps]
                    for j in range(8):
                        for i in (j%2,1-j%2):
                            sync()
                            start=perf_counter()
                            out,stats=(native,translated)[i]()
                            sync()
                            stamps[i].append(1000*(perf_counter()-start))
                            if j in (0,7):
                                assert out.is_mps and stats.is_mps and out.dtype==dtype and stats.dtype==torch.float32
                                for k,(a,b) in enumerate(((out,ref),(stats,inv))):
                                    delta=(a.cpu().double()-b.double()).abs()
                                    rel=float(delta.norm()/b.double().norm().clamp_min(1e-12))
                                    assert rel<(1e-5 if k or dtype==torch.float32 else .001 if dtype==torch.float16 else .008),rel
                                    assert delta.max()<=max(1e-6,2*torch.finfo(a.dtype).eps*float(b.abs().max()),1e-5*float(b.abs().max()))
                                    errors[i][k]=max(errors[i][k],rel)
                    rows.append(dict(offset=bool(offset),dtype=str(dtype),shape=[count,width],errors=errors,
                        first_ms=[s[0] for s in stamps],warm_ms=[s[1:] for s in stamps],
                        median_ms=[median(s[1:]) for s in stamps]))
        print(mode,len(rows),ctx.counts)
        return dict(mode=mode,device='mps',fallback='0',source=info,rows=rows,setup_s=setup,calls=dict(ctx.counts))


if __name__=='__main__':
    mode=sys.argv[1]
    (OUT/f'{mode}.json').write_text(json.dumps(run(mode),indent=2,allow_nan=False)+'\n')
