"""Test two compatible projection implementations with unchanged chunk boundaries."""
from video import root,out,prompts
from approx import torch,mx,session,encode,release,sample,fastwan,TinyDecoder,latent_shape,compare
from fusion import rounded
from rotate import rotate
from wan_mlx import Block
import time,json,numpy as np,hashlib

class Candidate(Block):
    def project(self,name,x,rope=None):
        if rope is None or name not in ('attn1.q','attn1.k'):
            return super().project(name,x,rope)
        k=name[-1]
        y=self.linears['attn1.to_'+k](x)
        w=self.other['attn1.norm_'+k+'.weight']
        if self.mode=='fused':
            return rounded(y,w,*rope,separate=True)
        return rotate(mx.fast.rms_norm(y,w,1e-6),*rope,4)

def candidate(b,name):
    obj=Candidate.__new__(Candidate)
    obj.__dict__.update(vars(b),mode=name)
    return obj

def run():
    assert mx.default_device()==mx.gpu
    mx.set_cache_limit(768<<20)
    torch.set_num_threads(4)
    dest=root/'evidence/next/exact.json'
    data=json.loads(dest.read_text()) if dest.exists() else {}
    names=['control','fused','rotate']
    net=fastwan(rows=512,head_chunk=1)
    layers=net.stack.layers
    decoder=TinyDecoder()
    def sync():mx.synchronize();torch.mps.synchronize()
    for j,(idx,seed) in enumerate([(0,108),(2,209),(3,882)]):
        r=data.setdefault(str(idx),[])
        if len(r)==9:continue
        context=encode([prompts[j]]).half()
        release()
        ref=np.load(out/f'reference-{idx}.npy')
        base=np.load(out/f'z-control-{idx}.npy')
        for i in range(3):
            f=(i+j)%3
            for name in names[f:]+names[:f]:
                if any(a['round']==i and a['name']==name for a in r):continue
                net.stack.layers=layers if name=='control' else [candidate(b,name) for b in layers]
                rng=torch.Generator().manual_seed(seed)
                z=torch.randn(latent_shape(320,192,17),generator=rng).to('mps')
                sync();mx.reset_peak_memory();t=time.perf_counter()
                z,_=sample(net,context,z,rng)
                sync();den=time.perf_counter()-t
                rgb=decoder.decode(z)
                sync();elapsed=time.perf_counter()-t
                latent=z.cpu().numpy()
                assert np.isfinite(latent).all() and rgb.shape==(17,192,320,3)
                if i==0:np.save(out/f'precision-{name}-{idx}.npy',rgb)
                row=dict(name=name,round=i,seed=seed,denoise_s=den,including_decoder_s=elapsed,mlx_peak=mx.get_peak_memory(),
                         sha=hashlib.sha256(rgb.tobytes()).hexdigest(),latent_exact=bool(np.array_equal(latent,base)),
                         latent_rel_l2=float(np.linalg.norm(latent-base)/np.linalg.norm(base)),**compare(rgb,ref))
                r.append(row)
                print(idx,name,round(den,3),row['latent_exact'],row['exact'],flush=True)
                dest.write_text(json.dumps(data,indent=2,allow_nan=False))
if __name__=='__main__':
    with session('mps'):run()
