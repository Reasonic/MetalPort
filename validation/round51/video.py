"""Use a single upstream WanPipeline per process with a pre-encoded prompt."""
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
from safetensors.torch import load_file
import diffusers
from diffusers import WanPipeline, WanTransformer3DModel, AutoencoderKLWan, UniPCMultistepScheduler

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[1]
MODEL=ROOT/'.cache/round51/wan'
OUT=ROOT/'outputs/round51'


def run(mode,case,*,target=OUT,precision=torch.bfloat16):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    assert diffusers.__version__=='0.35.2'
    cfg=json.loads((MODEL/'model_index.json').read_bytes())
    assert cfg['expand_timesteps'] and cfg['_class_name']=='WanPipeline'
    frames,h,w,steps,guidance,reps={'small':(9,160,256,4,1.,3),'clip':(17,192,320,20,5.,0),'wide':(17,384,640,25,5.,0),
                                  'lake':(9,544,960,28,3.5,0)}[case]
    sync=torch.mps.synchronize
    mem=torch.mps.current_allocated_memory
    f=OUT/'context.safetensors'
    assert hashlib.sha256(f.read_bytes()).hexdigest()==json.loads((OUT/'encode.json').read_bytes())['context_sha256']
    prompt=load_file(str(f))['context']
    noise=torch.randn((1,48,(frames-1)//4+1,h//16,w//16),generator=torch.Generator().manual_seed(108))
    print(mode,case,'loading',flush=True)
    load=perf_counter()
    dit=WanTransformer3DModel.from_pretrained(MODEL/'transformer',local_files_only=True,torch_dtype=precision,
                                             use_safetensors=True,low_cpu_mem_usage=True).eval()
    vae=AutoencoderKLWan.from_pretrained(MODEL/'vae',local_files_only=True,torch_dtype=torch.float32,
                                        use_safetensors=True,low_cpu_mem_usage=True).eval()
    scheduler=UniPCMultistepScheduler.from_pretrained(MODEL/'scheduler',local_files_only=True)
    load_s=perf_counter()-load
    print('loaded',load_s,flush=True)
    with ExitStack() as stack:
        stack.enter_context(torch.inference_mode())
        active=None
        if mode in ('source','dynamic'):
            import metalport
            active=stack.enter_context(metalport.enable('mps',root=HERE,placement=mode))
        elif mode in ('mpsify','TorchDevice'):
            sys.path.insert(1,str(ROOT/'validation/round41'))
            from segment import competitor
            competitor(mode)
        else:
            assert mode=='native'
        import backend51
        t=perf_counter()
        if mode=='native':
            dit,vae,emb,z=dit.to('mps'),vae.to('mps'),prompt.to('mps'),noise.to('mps')
        else:
            dit,vae,emb,z=backend51.deploy(dit,vae,prompt,noise)
        assert all(p.is_mps for m in (dit,vae) for p in m.parameters()) and emb.is_mps and z.is_mps
        pipe=WanPipeline(tokenizer=None,text_encoder=None,transformer=dit,vae=vae,scheduler=scheduler,
                         expand_timesteps=cfg['expand_timesteps'])
        pipe.set_progress_bar_config(disable=True)
        sync()
        place_s=perf_counter()-t
        print('placed',place_s,mem(),flush=True)
        args=dict(prompt_embeds=emb[:1],negative_prompt_embeds=emb[1:],height=h,width=w,num_frames=frames,
                  num_inference_steps=steps,guidance_scale=guidance,output_type='pt')
        times=[]
        samples=[]
        saved=None
        for i in range(reps+1):
            latents=z.clone()
            sync()
            t=perf_counter()
            out=pipe(latents=latents,**args).frames
            sync()
            times.append(perf_counter()-t)
            samples.append(mem())
            print(i,out.shape,out.device,out.dtype,times[-1],samples[-1],flush=True)
            assert out.shape==(1,frames,3,h,w) and out.isfinite().all()
            host=out.detach().float().cpu().contiguous()
            assert host.std()>.01 and float(host.diff(dim=1).abs().mean())>1e-5
            if i==0:
                saved=host
            else:
                torch.testing.assert_close(host,saved,atol=0,rtol=0)
            del out
        dest=target/(case+'-'+mode+'.npy')
        np.save(dest,saved.numpy())
        if case in ('clip','wide','lake'):
            from text_video import write_video
            write_video(target/('sailboat.mp4' if case=='clip' and mode=='source' else f'{case}-{mode}.mp4'),saved[0].permute(0,2,3,1).mul(255).round().byte().numpy(),12)
        report=dict(mode=mode,case=case,shape=list(saved.shape),steps=steps,guidance=guidance,seed=108,
                    pytorch=torch.__version__,diffusers=diffusers.__version__,fallback='0',
                    dit=str(dit.dtype),vae=str(vae.dtype),device='mps',live_bytes=samples,
                    load_s=load_s,placement_s=place_s,first_s=times[0],warm_s=times[1:],
                    median_s=median(times[1:]) if reps else None,motion=float(saved.diff(dim=1).abs().mean()),
                    output_sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),calls=dict(active.counts) if active else {})
        (target/(case+'-'+mode+'.json')).write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    run(*sys.argv[1:])
