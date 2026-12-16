"""Full Flux2KleinPipeline denoise and decode with an explicit separate Qwen3 stage."""
from contextlib import ExitStack
import hashlib
import json
import os
from pathlib import Path
from statistics import median
import sys
from time import perf_counter

import numpy as np
import torch
import diffusers
from diffusers import (Flux2Transformer2DModel, AutoencoderKLFlux2, Flux2KleinPipeline,
                       FlowMatchEulerDiscreteScheduler)
from safetensors.torch import load_file
from fetch import BASE, HERE, LOCK, verify

ROOT=HERE.parents[1]
OUT=ROOT/'outputs/round60'


@torch.inference_mode()
def run(mode,case):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    assert diffusers.__version__=='0.37.1'
    for name,ref in LOCK['files'].items():
        if not name.startswith(('tokenizer/','text_encoder/')):
            verify(BASE/name,ref)
    cfg=json.loads((BASE/'model_index.json').read_bytes())
    assert cfg['_class_name']=='Flux2KleinPipeline' and cfg['scheduler'][1]=='FlowMatchEulerDiscreteScheduler'
    sync=torch.mps.synchronize
    assert cfg['is_distilled']
    h,w,steps,reps={'small':(384,384,4,3),'sample':(576,768,4,0)}[case]
    name=case+'-'+mode
    file=OUT/'context.safetensors'
    assert hashlib.sha256(file.read_bytes()).hexdigest()==json.loads((OUT/'text.json').read_bytes())['sha256']
    data=load_file(str(file))
    prompt=data['context'].bfloat16()
    z=torch.randn((1,128,h//16,w//16),generator=torch.Generator().manual_seed(108))
    hashes=dict(noise=hashlib.sha256(z.numpy().tobytes()).hexdigest())
    t=perf_counter()
    dit=Flux2Transformer2DModel.from_pretrained(BASE/'transformer',local_files_only=True,
                low_cpu_mem_usage=True,torch_dtype=torch.bfloat16,use_safetensors=True).eval()
    assert dit.config.in_channels==128
    vae=AutoencoderKLFlux2.from_pretrained(BASE/'vae',local_files_only=True,torch_dtype=torch.bfloat16,
                                              low_cpu_mem_usage=True,use_safetensors=True).eval()
    scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(BASE/'scheduler',local_files_only=True)
    load_s=perf_counter()-t
    print('Loaded',load_s,flush=True)
    with ExitStack() as stack:
        active=None
        if mode in ('source','dynamic'):
            import metalport
            active=stack.enter_context(metalport.enable('mps',root=HERE,placement=mode))
        elif mode in ('mpsify','TorchDevice'):
            from validation.round41.segment import competitor
            competitor(mode)
        else:
            assert mode=='native'
        import place60
        t=perf_counter()
        if mode=='native':
            dit,vae,prompt,z=[x.to('mps') for x in (dit,vae,prompt,z)]
        else:
            dit,vae,prompt,z=place60.place(dit,vae,prompt,z)
        assert all(p.is_mps for m in (dit,vae) for p in m.parameters()) and all(t.is_mps for t in (prompt,z))
        pipe=Flux2KleinPipeline(scheduler,vae,None,None,dit,is_distilled=True)
        assert pipe.vae_scale_factor==8
        pipe.set_progress_bar_config(disable=True)
        sync()
        placement_s=perf_counter()-t
        print('Placed',placement_s,flush=True)
        times=[]
        live=[]
        for i in range(reps+1):
            args=dict(height=h,width=w,num_inference_steps=steps,guidance_scale=1.,
                      prompt_embeds=prompt,latents=z.clone(),output_type='pt')
            sync()
            start=perf_counter()
            frames=pipe(**args).images
            sync()
            times.append(perf_counter()-start)
            live.append(torch.mps.current_allocated_memory())
            print(name,i,times[-1],frames.shape,frames.device,live[-1],flush=True)
            assert frames.is_mps and frames.shape==(1,3,h,w)
            out=frames.float().cpu().contiguous()
            assert torch.isfinite(out).all() and out.std()>.04
            if not i:
                ref=out
            torch.testing.assert_close(out,ref,atol=0,rtol=0)
            del frames
        dest=OUT/(name+'.npy')
        np.save(dest,ref.numpy())
        if mode in ('source','dynamic'):
            from PIL import Image
            Image.fromarray(ref[0].permute(1,2,0).mul(255).round().byte().numpy()).save(OUT/(name+'.png'))
        hashes['frames']=hashlib.sha256(dest.read_bytes()).hexdigest()
        report=dict(mode=mode,case=case,device='mps',fallback='0',seed=108,steps=steps,guidance=1.,
                    shape=list(ref.shape),sha256=hashes,load_s=load_s,placement_s=placement_s,
                    first_s=times[0],warm_s=times[1:],median_s=median(times[1:]) if reps else None,
                    live_bytes=live,dit=str(dit.dtype),vae=str(vae.dtype),
                    std=float(ref.std()),calls=dict(active.counts) if active else {})
        (OUT/(name+'.json')).write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    run(*sys.argv[1:])
