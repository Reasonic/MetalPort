"""Single request attention against a double precision CPU reference."""
from pathlib import Path
import json
import math
import os
import sys
from statistics import median
from time import perf_counter

import torch

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
OUT=ROOT/'outputs/round93'
BASE=ROOT/'.cache/round93'
CASES=[(1,17,8,2,64,64),(7,19,6,2,32,48),(17,17,8,1,64,64),
       (67,129,8,4,128,128),(129,271,4,1,64,64)]


def rotate(x,start):
    n,h,d=x.shape
    i=torch.arange(n,dtype=torch.double)+start
    a=torch.outer(i/1.25,5000.**(-torch.arange(0,d,2,dtype=torch.double)/d))
    c,s=a.cos()[:,None],a.sin()[:,None]
    left,right=x.chunk(2,-1)
    return torch.cat((left*c-right*s,right*c+left*s),-1)


def reference(q,k,v,keep,rotary,cap,window,scale):
    q,k,v=[a.double() for a in (q,k,v)]
    if rotary:
        q,k=rotate(q,len(k)-len(q)),rotate(k,0)
    heads=torch.arange(q.size(1))//(q.size(1)//k.size(1))
    z=torch.einsum('thd,shd->hts',q,k[:,heads])*scale
    if cap:
        z=cap*(z/cap).tanh()
    if window>=0:
        valid=torch.arange(len(k))>=(torch.arange(len(q))[:,None]+len(k)-len(q)-window)
        keep=keep&valid
    a=z.masked_fill(~keep,-torch.inf).softmax(-1).nan_to_num()
    lse=torch.logsumexp(z.masked_fill(~keep,-torch.inf),-1).T/math.log(2)
    return torch.einsum('hts,shd->thd',a,v[:,heads]),lse


def run(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    if mode in ('mpsify','TorchDevice'):
        sys.path.insert(1,str(ROOT/'validation/round41'))
        from segment import competitor
        competitor(mode)
        try:
            import caller93
        except ModuleNotFoundError as e:
            assert e.name=='flashinfer'
            return dict(missing=e.name)
        raise AssertionError()
    import metalport
    from metalport.compat import prepare
    assert Path(metalport.__file__).resolve().parent==(BASE/'before' if mode=='before' else ROOT)/'metalport'
    count=prepare(HERE/'caller93.py')['review_count']
    if mode=='before':
        assert count>0
        return dict(review=count)
    assert count==0,count
    rows=[]
    sync=torch.mps.synchronize
    gen=torch.Generator().manual_seed(175)
    setup=perf_counter()
    with metalport.enable('mps',root=HERE,placement=mode) as active:
        import caller93
        setup=perf_counter()-setup
        for dtype in (torch.float32,torch.float16,torch.bfloat16):
            for i,(m,n,h,g,d,e) in enumerate(CASES):
                data=[torch.randn(shape,generator=gen).to(dtype) for shape in [(m,h,d),(n,g,d),(n,g,e)]]
                x,y,z=[t.to('mps') for t in data]
                for j in (0,1):
                    layout='NHD' if not j else 'HND'
                    k,v=(y,z) if not j else (y.transpose(0,1),z.transpose(0,1))
                    rotary=bool(j)
                    cap=1.7 if j else 0.
                    scale=d**-.5
                    window=11 if j else -1
                    custom=bool(i==1 or (i==4 and j))
                    if custom:
                        keep=torch.rand(m,n,generator=gen)>.35
                        keep[2]=False
                    else:
                        keep=torch.ones(m,n,dtype=torch.bool).tril(n-m)
                    gold,norm=reference(*data,keep,rotary,cap,window,scale)
                    opts=dict(return_lse=True,kv_layout=layout,window_left=window,sm_scale=scale,logits_soft_cap=cap)
                    if rotary:
                        opts.update(pos_encoding_mode='ROPE_LLAMA',rope_scale=1.25,rope_theta=5000.)
                    if custom:
                        opts['custom_mask']=keep.to('mps')
                    def invoke():
                        if m==1:
                            out,lse=caller93.single_decode_with_kv_cache(x[0],k,v,**opts)
                            return out[None],lse[None]
                        return caller93.single_prefill_with_kv_cache(x,k,v,causal=True,**opts)
                    # A second partition test uses the full positional frame
                    # for each disjoint mask, preserving RoPE offsets.
                    if m>1:
                        parts=[]
                        for idx in range(3):
                            args=dict(opts,custom_mask=(keep & (torch.arange(n)%3==idx)).to('mps'))
                            parts.append(caller93.single_prefill_with_kv_cache(x,k,v,**args))
                        merged=caller93.merge_states(*(torch.stack(vals,1) for vals in zip(*parts)))
                        pair=caller93.merge_state(*parts[0],*parts[1])
                        caller93.merge_state_in_place(*pair,*parts[2])
                        for val,state in (merged,pair):
                            torch.testing.assert_close(state.cpu().double(),norm,atol=5e-5,rtol=1e-5)
                            rel=float((val.cpu().double()-gold).norm()/gold.norm())
                            assert rel<{torch.float32:2e-5,torch.float16:.003,torch.bfloat16:.02}[dtype],rel
                    ms=[]
                    norm_errors=[]
                    errs=[]
                    for trial in range(7):
                        sync()
                        t=perf_counter()
                        out,state=invoke()
                        sync()
                        dt=1000*(perf_counter()-t)
                        if trial:
                            ms.append(dt)
                        else:
                            first=dt
                        assert out.is_mps and out.dtype==dtype and out.shape==gold.shape
                        assert state.is_mps and state.dtype==torch.float32 and state.shape==norm.shape
                        if trial in (0,6):
                            result=state.cpu().double()
                            torch.testing.assert_close(result,norm,atol=5e-5,rtol=1e-5)
                            live=norm.isfinite()
                            norm_errors.append(float((result[live]-norm[live]).abs().max()))
                            val=out.cpu().double()
                            rel=float((val-gold).norm()/gold.norm().clamp_min(1e-9))
                            assert rel<{torch.float32:2e-5,torch.float16:.003,torch.bfloat16:.02}[dtype],rel
                            if custom:
                                assert val[2].count_nonzero()==0
                            errs.append(rel)
                    rows.append(dict(shape=[m,n,h,g,d,e],dtype=str(dtype),layout=layout,rotary=rotary,
                                     custom=custom,lse_max=max(norm_errors),first_ms=first,ms=ms,median_ms=median(ms),relative_l2=max(errs)))
        return dict(setup_s=setup,device='mps',mode=mode,fallback='0',rows=rows,calls=dict(active.counts))


if __name__=='__main__':
    mode=sys.argv[1]
    data=run(mode)
    print(mode,data.get('calls',data))
    (OUT/(mode+'.json')).write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
