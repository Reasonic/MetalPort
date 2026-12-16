"""Run the original SDXL Turbo pipeline with explicit, reproducible initial noise."""
from contextlib import nullcontext
from pathlib import Path
import hashlib
import json
import math
import os
from statistics import median
import sys
from time import perf_counter
import torch
import diffusers
import transformers
from diffusers import StableDiffusionXLPipeline
from fetch import BASE,HERE,LOCK,verify

ROOT=HERE.parents[1]
OUT=ROOT/'outputs/round43'
PROMPT='A red sailboat on a calm blue lake with a white lighthouse on the shore, clear afternoon light, photograph'


def metrics(y,ref):
    d=y.float()-ref.float()
    return dict(mae=d.abs().mean().item(),max_abs=d.abs().max().item(),
                psnr=-10*math.log10(max(float(d.square().mean()),1e-16)),
                exact=bool(torch.equal(y,ref)))


def run(name):
    mode=name.split('-')[0]
    generator_device='mps' if '-alternate-' in name else 'cpu'
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    assert diffusers.__version__=='0.35.2' and transformers.__version__=='4.57.3'
    for f,ref in LOCK['files'].items():
        verify(BASE/f,ref)
    cpu=mode=='cpu'
    device='cpu' if cpu else 'mps'
    dtype=torch.float32 if cpu else torch.float16
    seed=108
    initial=torch.randn(1,4,64,64,generator=torch.Generator().manual_seed(seed),dtype=torch.float16)
    load=torch.load
    host=torch.Tensor.cpu
    sync=torch.mps.synchronize if not cpu else lambda:None
    memory=torch.mps.current_allocated_memory
    r=dict(generator_device=generator_device,mode=mode,device=device,fallback='0',dtype=str(dtype),prompt=PROMPT,seed=seed,
           noise=hashlib.sha256(initial.numpy().tobytes()).hexdigest(),torch=torch.__version__,
           transformers=transformers.__version__,diffusers=diffusers.__version__)
    start=perf_counter()
    pipe=StableDiffusionXLPipeline.from_pretrained(BASE,torch_dtype=dtype,variant='fp16',
        add_watermarker=False,use_safetensors=True,local_files_only=True,low_cpu_mem_usage=True)
    pipe.set_progress_bar_config(disable=True)
    r['load_s']=perf_counter()-start
    repeat=1 if cpu else 4
    if mode in ('mpsify','TorchDevice'):
        sys.path.insert(0,str(ROOT/'validation/round41'))
        from segment import competitor
        sys.path.pop(0)
        competitor(mode)
    session=nullcontext()
    if mode in ('source','dynamic'):
        import metalport
        session=metalport.enable('mps',root=HERE,placement=mode)
    with torch.inference_mode(),session as active:
        sync()
        t=perf_counter()
        if mode in ('native','cpu'):
            pipe,noise=pipe.to(device),initial.to(device,dtype)
        else:
            import backend
            assert Path(backend.__file__).resolve()==HERE/'backend.py'
            pipe,noise=backend.deploy(pipe,initial)
        sync()
        r['placement_s']=perf_counter()-t
        assert noise.device.type==device and torch.equal(host(noise).half(),initial)
        for model in (pipe.text_encoder,pipe.text_encoder_2,pipe.unet,pipe.vae):
            assert all(p.device.type==device and p.dtype==dtype for p in model.parameters())
        seen={}
        hooks=[]
        def observe(key):
            def check(module,args,result):
                y=result[0] if not isinstance(result,torch.Tensor) else result
                assert y.device.type==device
                seen[key]=dict(shape=list(y.shape),dtype=str(y.dtype))
            return check
        for key,model in [('text',pipe.text_encoder),('text2',pipe.text_encoder_2),
                          ('unet',pipe.unet),('decode',pipe.vae.decoder)]:
            hooks.append(model.register_forward_hook(observe(key)))
        times=[]
        for i in range(repeat):
            sample=noise.clone()
            gen=torch.Generator(device=generator_device).manual_seed(seed)
            sync()
            t=perf_counter()
            image=pipe(prompt=PROMPT,height=512,width=512,num_inference_steps=1,guidance_scale=0.,
                       latents=sample,generator=gen,output_type='pt').images
            sync()
            times.append((perf_counter()-t)*1000)
            if i==0:
                for h in hooks:
                    h.remove()
                assert len(seen)==4
                r['intermediates']=seen
            assert image.device.type==device and image.shape==(1,3,512,512)
            y=host(image).float()
            assert y.isfinite().all() and y.std()>.05 and y.min()>=0 and y.max()<=1
            if not i:
                first=y.clone()
            else:
                torch.testing.assert_close(y,first,atol=1e-5,rtol=1e-5)
            print(name,i,round(times[-1],2),flush=True)
        r.update(first_ms=times[0],ms=times[1:],median_ms=median(times[1:]) if not cpu else None,
                 calls=dict(active.counts) if active else {},live_bytes=memory() if not cpu else None)
        if cpu or name=='native-0':
            torch.save(y,OUT/(mode+'.pt'))
        if not cpu:
            for control in ('native','cpu'):
                ref=load(OUT/(control+'.pt'),map_location='cpu',weights_only=True)
                r[control]=metrics(y,host(ref))
            print(r['native'],r['cpu'],flush=True)
        return r


if __name__=='__main__':
    name=sys.argv[1]
    dest=OUT/(name+'.json')
    assert not dest.exists()
    data=run(name)
    dest.write_text(json.dumps(data,indent=2,allow_nan=False)+'\n')
