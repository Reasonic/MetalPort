"""Full LTXPipeline denoise and decode with an explicit separate T5 stage."""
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
from diffusers import (LTXVideoTransformer3DModel, AutoencoderKLLTXVideo, LTXPipeline,
                       FlowMatchEulerDiscreteScheduler)
from safetensors.torch import load_file
from fetch import BASE, HERE, LOCK, verify

ROOT=HERE.parents[1]
OUT=ROOT/'outputs/round57'


@torch.inference_mode()
def run(mode,case):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    assert diffusers.__version__=='0.35.2'
    for name,ref in LOCK['files'].items():
        if not name.startswith(('tokenizer/','text_encoder/')):
            verify(BASE/name,ref)
    cfg=json.loads((BASE/'model_index.json').read_bytes())
    assert cfg['_class_name']=='LTXPipeline' and cfg['scheduler'][1]=='FlowMatchEulerDiscreteScheduler'
    sync=torch.mps.synchronize
    frame_count,h,w,steps,reps={'small':(17,192,320,8,3),'sample':(25,320,512,30,0)}[case]
    name=case+'-'+mode
    file=OUT/'context.safetensors'
    assert hashlib.sha256(file.read_bytes()).hexdigest()==json.loads((OUT/'text.json').read_bytes())['sha256']
    data=load_file(str(file))
    prompt=data['context'].bfloat16()
    mask=data['mask']
    initial=torch.randn((1,128,(frame_count-1)//8+1,h//32,w//32),generator=torch.Generator().manual_seed(108))
    z=LTXPipeline._pack_latents(initial,1,1)
    hashes=dict(noise=hashlib.sha256(z.numpy().tobytes()).hexdigest())
    t=perf_counter()
    dit=LTXVideoTransformer3DModel.from_pretrained(BASE/'transformer',local_files_only=True,
                low_cpu_mem_usage=True,torch_dtype=torch.bfloat16,use_safetensors=True).eval()
    assert dit.config.in_channels==128 and dit.config.patch_size==dit.config.patch_size_t==1
    vae=AutoencoderKLLTXVideo.from_pretrained(BASE/'vae',local_files_only=True,torch_dtype=torch.float32,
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
        import place57
        t=perf_counter()
        if mode=='native':
            dit,vae,prompt,mask,z=[x.to('mps') for x in (dit,vae,prompt,mask,z)]
        else:
            dit,vae,prompt,mask,z=place57.place(dit,vae,prompt,mask,z)
        assert all(p.is_mps for m in (dit,vae) for p in m.parameters()) and all(t.is_mps for t in (prompt,mask,z))
        pipe=LTXPipeline(scheduler,vae,None,None,dit)
        assert pipe.vae_spatial_compression_ratio==32 and pipe.vae_temporal_compression_ratio==8
        pipe.set_progress_bar_config(disable=True)
        sync()
        placement_s=perf_counter()-t
        print('Placed',placement_s,flush=True)
        times=[]
        live=[]
        for i in range(reps+1):
            args=dict(height=h,width=w,num_frames=frame_count,num_inference_steps=steps,guidance_scale=3.,
                      prompt_embeds=prompt[:1],negative_prompt_embeds=prompt[1:],frame_rate=25,
                      prompt_attention_mask=mask[:1],negative_prompt_attention_mask=mask[1:],
                      generator=torch.Generator().manual_seed(108),latents=z.clone(),output_type='pt')
            sync()
            start=perf_counter()
            frames=pipe(**args).frames
            sync()
            times.append(perf_counter()-start)
            live.append(torch.mps.current_allocated_memory())
            print(name,i,times[-1],frames.shape,frames.device,live[-1],flush=True)
            assert frames.is_mps and frames.shape==(1,frame_count,3,h,w)
            out=frames.float().cpu().contiguous()
            assert torch.isfinite(out).all() and out.std()>.04 and out.diff(dim=1).abs().mean()>1e-5
            if not i:
                ref=out
            torch.testing.assert_close(out,ref,atol=0,rtol=0)
            del frames
        dest=OUT/(name+'.npy')
        np.save(dest,ref.numpy())
        if mode in ('source','dynamic'):
            from text_video import write_video
            write_video(OUT/(name+'.mp4'),ref[0].permute(0,2,3,1).mul(255).round().byte().numpy(),25)
        hashes['frames']=hashlib.sha256(dest.read_bytes()).hexdigest()
        report=dict(mode=mode,case=case,device='mps',fallback='0',seed=108,steps=steps,guidance=3.,
                    shape=list(ref.shape),sha256=hashes,load_s=load_s,placement_s=placement_s,
                    first_s=times[0],warm_s=times[1:],median_s=median(times[1:]) if reps else None,
                    live_bytes=live,dit=str(dit.dtype),vae=str(vae.dtype),
                    motion=float(ref.diff(dim=1).abs().mean()),calls=dict(active.counts) if active else {})
        (OUT/(name+'.json')).write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    run(*sys.argv[1:])
