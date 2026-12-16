"""Research only. Compare sparse, temporal and precision experiments with dense FastWan."""
import json,time,sys,hashlib
from pathlib import Path
from video import root,out,prompts
import numpy as np
from wan_trials import torch,mx,fastwan,session,encode,release,sample
from wan_mlx import modulate,full_attention_by_head,head_major_chunks
from wan_tiny import TinyDecoder
from experiments.next.fastwan import latent_shape
from metalport.mlx_ops import Linear
from fusion import norm_rotate

def geometry(t,h,w):
    grid=np.arange(t*h*w).reshape(t,h,w)
    p=np.pad(grid,[(0,-n%4) for n in grid.shape],constant_values=-1)
    a,b,c=p.shape
    slots=p.reshape(a//4,4,b//4,4,c//4,4).transpose(0,2,4,1,3,5).reshape(-1,64)
    return mx.array(np.maximum(slots,0).astype(np.int32)),mx.array(slots>=0),mx.array(np.argsort(slots.ravel())[-grid.size:].astype(np.int32))

def sparse(q,k,v,g,layout):
    """Batch 1. Route half the 4x4x4 tiles per head, excluding edge padding."""
    slots,valid,rev=layout
    h,d=q.shape[2:]
    n=len(slots)
    def tile(x):
        return x[0,slots].transpose(2,0,1,3)
    def pool(y):
        return mx.sum(y.astype(mx.float32)*valid[None,:,:,None],axis=2)/mx.sum(valid,axis=1)[None,:,None]
    a,b,c=map(tile,(q,k,v))
    scores=(pool(a)@pool(b).swapaxes(-1,-2))*d**-.5
    route=mx.argsort(-scores,axis=-1)[:,:,:(n+1)//2]
    batch=mx.arange(h)[:,None,None]
    def gather(x):return x[batch,route].reshape(h,n,-1,d)
    logits=(a.astype(mx.float32)@gather(b).astype(mx.float32).swapaxes(-1,-2))*d**-.5
    weights=mx.softmax(mx.where(valid[route].reshape(h,n,1,-1),logits,-float('inf')),axis=-1)
    y=weights.astype(v.dtype)@gather(c)
    if g is not None:
        coarse=mx.softmax(scores,axis=-1)@pool(c)
        y=y+tile(g)*coarse[:,:,None,:]
    return y.transpose(1,2,0,3).reshape(-1,h,d)[rev][None].astype(q.dtype)

class Trial:
    def __init__(self,b,gate,name,layout):
        self.b,self.gate,self.name,self.layout=b,gate,name,layout
        self.project=b.project
        self.step=0
    def chunked(self,x,t,rope,kv,rows,indices,head_chunk):
        b=self.b
        self.step+=1
        assert x.shape[1]==1200 and indices is None and head_chunk==1
        shift,scale,gate,fs,fc,fg=mx.split(b.other['scale_shift_table']+t,6,axis=1)
        n=modulate(x,scale,shift)
        if self.name in ('magnitude','delta'):
            val=x[0].astype(mx.float32)
            if self.name=='delta':
                delta=val[240:]-val[:-240]
                rank=mx.argsort(-mx.sum(delta*delta,axis=-1))
                chosen=mx.concatenate([mx.arange(240),mx.sort(rank[:480]).astype(mx.int32)+240])
            else:
                chosen=mx.sort(mx.argsort(-mx.sum(val*val,axis=-1))[:720])
            return b.chunked(x,t,rope,kv,rows,chosen,head_chunk)
        def project(key):
            if self.name=='fused':
                return norm_rotate(b.linears['attn1.to_'+key](n),b.other['attn1.norm_'+key+'.weight'],*rope)
            return b.project('attn1.'+key,n,rope)
        if self.name=='reuse' and self.step==3:
            y=self.saved
            del self.saved
        else:
            q,k,v=project('q'),project('k'),b.project('attn1.v',n)
            if self.name in ('vsa','blocks'):
                g=self.gate(n).reshape(q.shape) if self.name=='vsa' else None
                y=sparse(q,k,v,g,self.layout)
            else:
                if self.name=='bf16':
                    q,k,v=(z.astype(mx.bfloat16) for z in (q,k,v))
                y=full_attention_by_head(q,head_major_chunks([k]),head_major_chunks([v]),1).astype(x.dtype)
                if self.name=='reuse' and self.step==2:self.saved=y
        z=b.finish(x,y,gate,fs,fc,fg,kv)
        mx.eval(z)
        return z

def compare(a,b):
    e=a.astype(float)-b.astype(float)
    mse=np.mean(e**2)
    return dict(psnr=10*np.log10(255**2/mse) if mse else None,exact=not bool(mse),mae=float(np.mean(abs(e))),
            max_abs=float(abs(e).max()),temporal_mae=float(abs(np.diff(e,axis=0)).mean()))

def run():
    assert mx.default_device()==mx.gpu
    mx.set_cache_limit(768<<20)
    torch.set_num_threads(4)
    dest=root/'evidence/next/approx.json'
    data=json.loads(dest.read_text()) if dest.exists() else {}
    names=['control','vsa','blocks','magnitude','delta','reuse','bf16','fused','nine']
    net=fastwan(rows=512,head_chunk=1)
    layers=net.stack.layers
    decoder=TinyDecoder()
    from safetensors import safe_open
    gates=[]
    with safe_open(root/'.cache/ports/fastwan/diffusion_pytorch_model.safetensors',framework='pt') as f:
        for i in range(len(layers)):
            gates.append(Linear(*(mx.array(f.get_tensor(f'blocks.{i}.to_gate_compress.{p}').half().numpy()) for p in ('weight','bias'))))
    layout=geometry(5,12,20)
    def sync():mx.synchronize();torch.mps.synchronize()
    for j,(idx,seed) in enumerate([(0,108),(2,209),(3,882)]):
        r=data.setdefault(str(idx),{})
        if all(name in r for name in names):continue
        context=encode([prompts[j]]).half()
        release()
        ref=np.load(out/f'reference-{idx}.npy')
        for name in names[j:]+names[:j]:
            if name in r:continue
            frames=9 if name=='nine' else 17
            net.stack.layers=layers if name=='nine' else [Trial(b,g,name,layout) for b,g in zip(layers,gates)]
            rng=torch.Generator().manual_seed(seed)
            z=torch.randn(latent_shape(320,192,frames),generator=rng).to('mps')
            sync();mx.reset_peak_memory();t=time.perf_counter()
            z,_=sample(net,context,z,rng)
            sync();den=time.perf_counter()-t
            rgb=decoder.decode(z)
            sync();elapsed=time.perf_counter()-t
            latent=z.cpu().numpy()
            assert np.isfinite(latent).all() and rgb.shape==(frames,192,320,3)
            np.save(out/f'trial-{name}-{idx}.npy',rgb)
            np.save(out/f'z-{name}-{idx}.npy',latent)
            row=dict(seed=seed,denoise_s=den,including_decoder_s=elapsed,mlx_peak=mx.get_peak_memory(),
                     sha=hashlib.sha256(rgb.tobytes()).hexdigest())
            if frames==17:row.update(compare(rgb,ref))
            r[name]=row
            print(idx,name,round(den,3),row.get('psnr'),flush=True)
            dest.write_text(json.dumps(data,indent=2,allow_nan=False))
        base=np.load(out/f'z-control-{idx}.npy')
        for name in names[:-1]:
            z=np.load(out/f'z-{name}-{idx}.npy')
            r[name]['latent_rel_l2']=float(np.linalg.norm(z-base)/np.linalg.norm(base))
        dest.write_text(json.dumps(data,indent=2,allow_nan=False))
if __name__=='__main__':
    with session('mps'):run()
