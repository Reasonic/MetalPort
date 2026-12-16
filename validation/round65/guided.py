"""Controlled reruns of the failed low-resolution clip. Keep all checkpoint files unchanged."""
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
from diffusers import WanPipeline, WanTransformer3DModel, AutoencoderKLWan, UniPCMultistepScheduler

ROOT=Path(__file__).resolve().parents[2]
TARGET=ROOT/'outputs/round65'
PRIOR=ROOT/'outputs/round51'
SRC=ROOT/'validation/round51'
MODEL=ROOT/'.cache/round51/wan'
sys.path.insert(1,str(SRC))


def run(mode,cases):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    assert diffusers.__version__=='0.35.2'
    from fetch import verify,LOCK
    for name,ref in LOCK['files'].items():
        verify(MODEL/name,ref)
    f=PRIOR/'context.safetensors'
    assert hashlib.sha256(f.read_bytes()).hexdigest()==json.loads((PRIOR/'encode.json').read_bytes())['context_sha256']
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
        latent=torch.randn((1,48,5,12,20),generator=torch.Generator().manual_seed(108))
        if mode=='native':
            dit,vae,emb,z=dit.to('mps'),vae.to('mps'),ctx.to('mps'),latent.to('mps')
        else:
            dit,vae,emb,z=backend51.deploy(dit,vae,ctx,latent)
        assert all(p.is_mps for net in (dit,vae) for p in net.parameters()) and emb.is_mps and z.is_mps
        torch.mps.synchronize()
        place=perf_counter()-t
        for case in cases:
            shift,guidance=map(float,case.split('-'))
            assert shift in (1,2,3,5) and guidance in (1,2,3,5)
            scheduler=UniPCMultistepScheduler.from_pretrained(MODEL/'scheduler',local_files_only=True,flow_shift=shift)
            assert scheduler.config.flow_shift==shift
            pipe=WanPipeline(tokenizer=None,text_encoder=None,transformer=dit,vae=vae,scheduler=scheduler,
                             expand_timesteps=True)
            pipe.set_progress_bar_config(disable=True)
            latent_stats=[]
            def capture(pipe,i,t,kwargs):
                y=kwargs['latents']
                latent_stats.append(torch.stack((y.mean(),y.std(),y.abs().amax())))
                return kwargs
            noise=z.clone()
            torch.mps.synchronize()
            print('start',mode,case,flush=True)
            t=perf_counter()
            out=pipe(latents=noise,prompt_embeds=emb[:1],negative_prompt_embeds=emb[1:],height=192,width=320,
                     num_frames=17,num_inference_steps=20,guidance_scale=guidance,output_type='pt',
                     callback_on_step_end=capture).frames
            torch.mps.synchronize()
            elapsed=perf_counter()-t
            assert out.shape==(1,17,3,192,320) and out.isfinite().all()
            host=out.float().cpu().contiguous()
            tag=case+'-'+mode
            target=TARGET/(tag+'.npy')
            np.save(target,host.numpy())
            stats=torch.stack(latent_stats).cpu()
            assert stats.shape==(20,3) and stats.isfinite().all()
            record=dict(mode=mode,device='mps',fallback='0',shape=list(host.shape),load_s=load,place_s=place,
                        shift=shift,guidance=guidance,steps=20,seed=108,seconds=elapsed,
                        sha256=hashlib.sha256(target.read_bytes()).hexdigest(),latent_stats=stats.tolist(),
                        calls=dict(active.counts) if active else {})
            (TARGET/(tag+'.json')).write_text(json.dumps(record,indent=2,allow_nan=False)+'\n')
            print(tag,elapsed,stats[-1].tolist(),flush=True)
            del pipe,out


if __name__=='__main__':
    run(sys.argv[1],sys.argv[2:])
