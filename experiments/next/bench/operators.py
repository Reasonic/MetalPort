"""Local optional provider trials. No monkey patching and no implicit fallback."""
import sys,time,json,os,statistics
from pathlib import Path
root=Path(__file__).resolve().parents[3]
sys.path[:0]=[str(root),str(root/'.cache/next/ops'),str(root/'.cache/next/correlation')]
os.environ['PYTORCH_ENABLE_MPS_FALLBACK']='0'
import torch
from torch.nn import functional as F
from metalport.metal_candidates import _correlation
from metalport.motion import _shifted
from metalport.attention import flash_attn_func
from metalport.runtime import session

torch.set_num_threads(4)
kind=sys.argv[1]
trial=int(sys.argv[2])
out=root/f'outputs/next/op-{kind}-{trial}.json'
assert not out.exists()
records={}
generator=torch.Generator().manual_seed(108+trial)
sync=torch.mps.synchronize
def evaluate(name,methods,ref,tol,rtol):
    result=records[name]={}
    for key,fn in methods.items():
        row=result[key]={}
        try:
            sync()
            t=time.perf_counter()
            y=fn()
            sync()
            row['first_ms']=1000*(time.perf_counter()-t)
            assert y.device.type=='mps' and y.shape==ref.shape and y.is_contiguous()
            assert y.dtype==(torch.float32 if kind=='corr' else torch.float16)
            diff=(y.cpu().float()-ref).double()
            assert diff.isfinite().all()
            row.update(max_abs=diff.abs().max().item(),relative_l2=(diff.norm()/ref.double().norm()).item())
            assert row['max_abs']<=tol and row['relative_l2']<=rtol
            for _ in range(3):fn()
            sync()
            row['warm_ms']=[]
        except Exception as e:row['error']=type(e).__name__+' '+str(e)[:230]
    keys=[k for k,v in result.items() if 'warm_ms' in v]
    for i in range(12):
        j=(i+trial)%len(keys)
        order=keys[j:]+keys[:j]
        for key in order if (i//len(keys))%2==0 else reversed(order):
            sync()
            t=time.perf_counter()
            y=methods[key]()
            sync()
            result[key]['warm_ms'].append(1000*(time.perf_counter()-t))
            del y
    for key in keys:result[key]['median_ms']=statistics.median(result[key]['warm_ms'])
    print(name,{k:r.get('median_ms',r.get('error')) for k,r in result.items()},flush=True)

with session('mps'):
    if kind=='corr':
        import mps_correlation as provider
        from mps_correlation import _C
        for c,h,w in [(196,7,16),(96,28,64),(32,112,256)]:
            a,b=[torch.randn(1,c,h,w,generator=generator) for _ in range(2)]
            def native(a,b):
                x=F.pad(b,(4,4,4,4)).unfold(2,9,1).unfold(3,9,1)
                return (a[...,None,None]*x).mean(1).permute(0,3,4,1,2).flatten(1,2).contiguous()
            ref=native(a,b)
            a,b=a.to('mps'),b.to('mps')
            evaluate(str((c,h,w)),dict(native=lambda:native(a,b),reference=lambda:_shifted(a,b,4,1,1),
                    metal=lambda:_correlation(a,b,4,1,1),mpsops=lambda:provider.correlation(a,b)/c),ref,2e-5,1e-5)
    else:
        import mps_flash_attn as provider
        assert provider.is_available(),provider._IMPORT_ERROR
        for n,h,d,causal in [(256,4,64,True),(1024,8,64,False),(2048,12,128,False)]:
            src=[torch.randn(1,n,h,d,generator=generator).half() for _ in range(3)]
            def bh(t):return t.transpose(1,2)
            ref=bh(F.scaled_dot_product_attention(*[bh(t.float()) for t in src],is_causal=causal))
            q,k,v=[t.to('mps') for t in src]
            evaluate(str((n,h,d,causal)),dict(
                native=lambda:bh(F.scaled_dot_product_attention(bh(q),bh(k),bh(v),is_causal=causal)).contiguous(),
                metalport=lambda:flash_attn_func(q,k,v,causal=causal),
                mpsops=lambda:bh(provider.flash_attention(bh(q),bh(k),bh(v),is_causal=causal)).contiguous()),ref,.002,.001)
out.write_text(json.dumps(records,indent=2,allow_nan=False))
