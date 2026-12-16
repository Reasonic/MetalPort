"""Direct dense control and independent FP64 position biases versus tiled ALiBi."""
import json,os,sys,math
from statistics import median
from time import perf_counter
from pathlib import Path
import torch
import metalport

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round99'
HERE=Path(__file__).parent/'callers'
sys.path.insert(0,str(HERE))


def reference(q,k,v,mask,window,dtype,scale,cap):
    m,h,d=q.shape
    n,g,_=k.shape
    power=2**int(math.log2(h))
    slopes=[(2**(-8/power))**i for i in range(1,power+1)]
    slopes.extend((2**(-4/power))**(i*2+1) for i in range(h-power))
    delta=torch.arange(n,device=q.device)-torch.arange(m,device=q.device)[:,None]
    z=torch.matmul(q.to(dtype).transpose(0,1),k.to(dtype).repeat_interleave(h//g,1).permute(1,2,0))*scale
    scores=z+torch.tensor(slopes,device=q.device,dtype=dtype)[:,None,None]*delta.to(dtype)
    scores=cap*torch.tanh(scores*scale/cap)
    keep=delta<=n-m if mask is None else mask
    if window>=0:
        keep=keep & (delta>=n-m-window)
    live=keep.any(-1,keepdim=True)
    safe=scores.masked_fill(~keep,-torch.inf).masked_fill(~live,0)
    probs=safe.softmax(-1).masked_fill(~live,0)
    y=probs@v.to(dtype).repeat_interleave(h//g,1).transpose(0,1)
    state=torch.logsumexp(safe,dim=2).T/math.log(2.)
    return y.transpose(0,1),state.masked_fill(~live,-torch.inf)


def main(mode):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    if mode=='before':
        from metalport.infer_attention import single_prefill_with_kv_cache as prefill
        from metalport.runtime import Unsupported
        with torch.inference_mode():
            x=torch.zeros(3,2,8)
            try:
                prefill(x,x,x,pos_encoding_mode='ALIBI',logits_soft_cap=1.)
            except Unsupported:
                return dict(rejected=True)
        raise AssertionError()
    if mode in ('mpsify','TorchDevice'):
        from validation.round41.segment import competitor
        competitor(mode)
        try:
            import capped99
        except ModuleNotFoundError as e:
            assert e.name=='flashinfer'
            return dict(missing=e.name)
        raise AssertionError('matched run needed')
    isolated=mode.startswith('isolated')
    rows=[]
    with metalport.enable('mps',root=HERE,placement=mode.split('-')[-1]) as ctx:
        t=perf_counter()
        import capped99
        setup=perf_counter()-t
        sync=torch.mps.synchronize
        gen=torch.Generator().manual_seed(980)
        for i,(m,n,h,g,d,e) in enumerate([(1,41,6,2,32,20),(7,11,8,1,64,64),
                                         (13,19,10,5,32,48),(129,257,6,2,32,32),
                                         (513,1025,8,2,32,16)]):
            scale,cap=[(.125,1.5),(.2,.75),(.5,3.),(.25,1.3),(.125,1.75)][i]
            window=8 if i in (1,2) else -1
            for dtype in ([torch.float32] if i==4 else [torch.float32,torch.float16,torch.bfloat16]):
                cpu=[torch.randn(shape,generator=gen).to(dtype) for shape in ((m,h,d),(n,g,d),(n,g,e))]
                keep=None
                if i in (2,3,4):
                    keep=torch.rand(m,n,generator=gen)>.4
                    keep[1]=False
                gold,lse=reference(*cpu,keep,window,torch.float64,scale,cap)
                x,y,z=[t.to('mps') for t in cpu]
                mask=keep.to('mps') if keep is not None else None
                for layout in ['NHD','HND']:
                    k,v=(y,z) if layout=='NHD' else (y.transpose(0,1),z.transpose(0,1))
                    samples=[[],[]]
                    peaks=[None,None]
                    for step in range(4):
                        for j in (step%2,1-step%2):
                            sync()
                            if isolated and step==1:
                                torch.accelerator.reset_peak_memory_stats()
                                start=torch.accelerator.memory_allocated()
                            t=perf_counter()
                            if j:
                                out,state=capped99.run(x,k,v,mask,layout,window,scale,cap)
                            else:
                                out,state=reference(x,y,z,mask,window,torch.float32,scale,cap)
                            sync()
                            samples[j].append(1000*(perf_counter()-t))
                            if isolated and step==1:
                                peaks[j]=torch.accelerator.max_memory_allocated()-start
                            assert out.is_mps and state.is_mps and state.dtype==torch.float32
                            assert not j or out.dtype==dtype
                            rel=float((out.cpu().double()-gold).norm()/gold.norm())
                            assert rel<(.0001 if dtype==torch.float32 else .005),rel
                            torch.testing.assert_close(state.cpu().double(),lse,atol=.00015,rtol=.00001)
                            if j:
                                error=rel
                            del out,state
                    rows.append(dict(scale=scale,cap=cap,shape=[m,n,h,g,d,e],layout=layout,dtype=str(dtype),l2=error,
                                     peak=peaks,first=[s[0] for s in samples],warm=[s[1:] for s in samples],
                                     median=[median(s[1:]) for s in samples]))
    return dict(rows=rows,mode=mode,device='mps',fallback='0',calls=dict(ctx.counts),setup=setup)


if __name__=='__main__':
    mode=sys.argv[1]
    r=main(mode)
    print(r.get('calls',r))
    (OUT/f'bias-{mode}.json').write_text(json.dumps(r,indent=2,allow_nan=False)+'\n')
