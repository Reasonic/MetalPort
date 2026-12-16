"""Denoise separately and persist the latent before decoding. Keep all checkpoint files unchanged."""
from pathlib import Path
import os
import sys
import hashlib
import json
from time import perf_counter
from contextlib import nullcontext

import torch
import numpy as np
from safetensors.torch import load_file
import diffusers
from diffusers import WanPipeline, WanTransformer3DModel, AutoencoderKLWan, FlowMatchEulerDiscreteScheduler

ROOT=Path(__file__).resolve().parents[2]
TARGET=ROOT/'outputs/round82'
PRIOR=ROOT/'outputs/round70'
SRC=ROOT/'validation/round51'
MODEL=ROOT/'.cache/round51/wan'
sys.path.insert(1,str(SRC))


def run(mode,cases):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    torch.mps.set_per_process_memory_fraction(0.80)
    assert diffusers.__version__=='0.35.2'
    from fetch import verify,LOCK
    for name,ref in LOCK['files'].items():
        verify(MODEL/name,ref)
    f=PRIOR/'context.safetensors'
    assert hashlib.sha256(f.read_bytes()).hexdigest()==json.loads((PRIOR/'encode.json').read_bytes())['new_sha']
    ctx=load_file(str(f))['context']
    cfg=json.loads((MODEL/'model_index.json').read_bytes())
    assert cfg['expand_timesteps'] and cfg['_class_name']=='WanPipeline'
    t=perf_counter()
    print(mode,'loading',flush=True)
    dit=WanTransformer3DModel.from_pretrained(MODEL/'transformer',local_files_only=True,torch_dtype=torch.bfloat16,
                                             use_safetensors=True,low_cpu_mem_usage=True).eval()
    vae=AutoencoderKLWan.from_pretrained(MODEL/'vae',local_files_only=True,torch_dtype=torch.float32,
                                        use_safetensors=True,low_cpu_mem_usage=True).eval()
    load=perf_counter()-t
    print('loaded',load,flush=True)
    if mode=='native':
        scope=nullcontext()
    else:
        import metalport
        scope=metalport.enable('mps',root=SRC,placement=mode)
    with torch.inference_mode(),scope as active:
        import backend51
        t=perf_counter()
        height,width,frames,steps=map(int,cases[0].split('x'))
        assert height%32==width%32==0 and frames%4==1
        latent=torch.randn((1,48,(frames-1)//4+1,height//16,width//16),generator=torch.Generator().manual_seed(108))
        if mode=='native':
            dit,vae,emb,z=dit.to('mps'),vae.to('mps'),ctx.to('mps'),latent.to('mps')
        else:
            dit,vae,emb,z=backend51.deploy(dit,vae,ctx,latent)
        assert all(p.is_mps for net in (dit,vae) for p in net.parameters()) and emb.is_mps and z.is_mps
        torch.mps.synchronize()
        place=perf_counter()-t
        for case in cases[1:]:
            shift,guidance=map(float,case.split('-'))
            assert shift in (1,2,3,5) and guidance in (1,2,3,3.5,4,5)
            scheduler=FlowMatchEulerDiscreteScheduler(num_train_timesteps=1000,shift=shift)
            assert scheduler.config.shift==shift
            pipe=WanPipeline(tokenizer=None,text_encoder=None,transformer=dit,vae=vae,scheduler=scheduler,
                             expand_timesteps=True)
            pipe.set_progress_bar_config(disable=True)
            latent_stats=[]
            memory=[]
            def capture(pipe,i,t,kwargs):
                y=kwargs['latents']
                latent_stats.append(torch.stack((y.mean(),y.std(),y.abs().amax())))
                torch.mps.synchronize()
                memory.append(torch.mps.driver_allocated_memory())
                if i%4==0:
                    print('step',i,round(memory[-1]/2**30,2),flush=True)
                return kwargs
            noise=z.clone()
            torch.mps.synchronize()
            print('start',mode,case,flush=True)
            t=perf_counter()
            out=pipe(latents=noise,prompt_embeds=emb[:1],negative_prompt_embeds=emb[1:],height=height,width=width,
                     num_frames=frames,num_inference_steps=steps,guidance_scale=guidance,output_type='latent',
                     callback_on_step_end=capture).frames
            torch.mps.synchronize()
            elapsed=perf_counter()-t
            assert out.shape==latent.shape and out.isfinite().all()
            host=out.float().cpu().contiguous()
            tag=cases[0]+'-'+case+'-'+mode
            target=TARGET/(tag+'.npy')
            np.save(target,host.numpy())
            stats=torch.stack(latent_stats).cpu()
            assert stats.shape==(steps,3) and stats.isfinite().all()
            record=dict(mode=mode,device='mps',fallback='0',shape=list(host.shape),load_s=load,place_s=place,
                        scheduler=type(scheduler).__name__,timesteps=scheduler.timesteps.tolist(),
                        shift=shift,guidance=guidance,steps=steps,seed=108,sampled_driver_bytes=memory,seconds=elapsed,
                        sha256=hashlib.sha256(target.read_bytes()).hexdigest(),latent_stats=stats.tolist(),
                        calls=dict(active.counts) if active else {})
            (TARGET/(tag+'.json')).write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
            print(tag,elapsed,stats[-1].tolist(),flush=True)
            del pipe,out


if __name__=='__main__':
    run(sys.argv[1],sys.argv[2:])
