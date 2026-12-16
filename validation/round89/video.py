"""Original Diffusers pipeline with the round 88 packed transformer and CPU prompts."""
from contextlib import nullcontext
from pathlib import Path
from time import perf_counter
import sys
import hashlib
import json
import os
import shutil
import gguf
import numpy as np
import torch
import diffusers
from diffusers import (HunyuanVideo15Pipeline,AutoencoderKLHunyuanVideo15,
                        FlowMatchEulerDiscreteScheduler,ClassifierFreeGuidance)
from diffusers.quantizers.gguf.utils import GGUFParameter
from safetensors.torch import load_file
import metalport
from metalport.streaming import stream_blocks
from fetch import DEST,ROOT,OUT
from validation.round88.measure import FILE,SHA,index,load,HunyuanVideo15Transformer3DModel

HERE=Path(__file__).resolve().parent


def guard():
    assert shutil.disk_usage(OUT).free>8*1024**3
    assert torch.mps.driver_allocated_memory()<12*1024**3


def prompts():
    file=OUT/'prompts.safetensors'
    assert hashlib.sha256(file.read_bytes()).hexdigest()==json.loads((OUT/'encode.json').read_bytes())['sha256']
    return load_file(file)


def stage(rows,place):
    packed=[]
    with FILE.open('rb') as f:
        for keys,shape,kind,offset in rows:
            size=int(np.prod(shape))
            if kind==1:
                dtype=np.float16
            else:
                assert len(shape)==2 and shape[1]%256==0
                size=size//256*{12:144,13:176}[kind]
                dtype=np.uint8
            f.seek(offset)
            data=np.fromfile(f,dtype=dtype,count=size)
            assert len(data)==size
            t=place(torch.from_numpy(data.reshape(shape if kind==1 else (shape[0],-1))))
            assert t.is_mps
            if kind!=1:
                t=GGUFParameter(t,quant_type=gguf.GGMLQuantizationType(kind))
            packed.append((keys,kind,t))
    return packed


@torch.inference_mode()
def run(mode,case,seed):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0' and diffusers.__version__=='0.37.1'
    assert mode in ('native','source','dynamic')
    torch.set_num_threads(4)
    torch.mps.set_per_process_memory_fraction(.65)
    sync=torch.mps.synchronize
    start=perf_counter()
    h,w,n,steps=map(int,case.split('x'))
    assert h%16==w%16==0 and n%4==1 and steps>0
    tag=f'{case}-{seed}-{mode}'
    with torch.device('meta'):
        model=HunyuanVideo15Transformer3DModel.from_config(HunyuanVideo15Transformer3DModel.load_config(DEST/'transformer')).half().eval()
        vae=AutoencoderKLHunyuanVideo15.from_config(AutoencoderKLHunyuanVideo15.load_config(DEST/'vae'))
    groups=index(model)
    scheduler=FlowMatchEulerDiscreteScheduler.from_pretrained(DEST/'scheduler',local_files_only=True)
    guider=ClassifierFreeGuidance.from_pretrained(DEST/'guider',local_files_only=True)
    assert scheduler.config.shift==5 and guider.config.guidance_scale==6
    cond=prompts()
    noise=torch.randn((1,32,(n-1)//4+1,h//16,w//16),generator=torch.Generator().manual_seed(seed)).half()
    stream=metalport.enable('mps',root=HERE,placement=mode) if mode!='native' else nullcontext()
    with stream as active:
        import backend89
        place=backend89.place if active else lambda t:t.to('mps')
        base=load(groups[-1],backend89.unpack)
        result=model.load_state_dict(base,assign=True,strict=False)
        assert len(result.missing_keys)==54*32 and not result.unexpected_keys
        assert all(k.startswith('transformer_blocks.') for k in result.missing_keys)
        assert all(t.is_mps for k,t in model.named_parameters() if not k.startswith('transformer_blocks.'))
        packed=[]
        for i in range(54):
            packed.append(stage(groups[i],place))
            if i%5==0:
                sync()
                guard()
        print(tag,'packed',torch.mps.driver_allocated_memory(),flush=True)
        count=0
        def materialize(i):
            nonlocal count
            assert count%54==i
            count+=1
            result={}
            for keys,kind,t in packed[i]:
                v=t if kind==1 else backend89.unpack(t)
                for key,part in zip(keys,v.chunk(len(keys))):
                    result[key.removeprefix(f'transformer_blocks.{i}.')]=part
            return result

        pipe=HunyuanVideo15Pipeline(None,None,model,vae,scheduler,None,None,guider)
        pipe.register_modules(vae=None)
        assert pipe._execution_device.type=='mps'
        pipe.set_progress_bar_config(disable=True)
        # All image and glyph tokens are masked for these text-only inputs.
        # Retain a single masked entry for each inactive branch.
        pipe.vision_num_semantic_tokens=1
        for prefix in ('','negative_'):
            assert not cond[prefix+'prompt_embeds_mask_2'].any()
            for name in ('prompt_embeds_2','prompt_embeds_mask_2'):
                key=prefix+name
                cond[key]=cond[key][:,:1].contiguous()
        cond={k:place(t) for k,t in cond.items()}
        z=place(noise)
        rows=[]
        def before(module,args,kwargs):
            nonlocal tick
            sync()
            tick=perf_counter()
        def after(module,args,out):
            sync()
            elapsed=perf_counter()-tick
            guard()
            t=out[0]
            assert t.shape==z.shape and t.is_mps and torch.isfinite(t).all(),len(rows)
            rows.append(dict(s=elapsed,sha256=hashlib.sha256(t.contiguous().cpu().numpy().tobytes()).hexdigest(),
                             driver=torch.mps.driver_allocated_memory()))
            if len(rows)%2==0:
                print(tag,len(rows)//2,round(elapsed,3),round(rows[-1]['driver']/1024**3,2),flush=True)
        tick=0
        model.register_forward_pre_hook(before,with_kwargs=True)
        model.register_forward_hook(after)
        with stream_blocks(model.transformer_blocks,materialize,device='mps'):
            sync()
            setup=perf_counter()-start
            start=perf_counter()
            y=pipe(height=h,width=w,num_frames=n,num_inference_steps=steps,latents=z,
                   output_type='latent',**cond).frames
            sync()
            elapsed=perf_counter()-start
        assert len(rows)==steps*2 and count==54*steps*2
        assert y.is_mps and torch.isfinite(y).all() and y.shape==z.shape
        assert all(p.is_meta for p in model.transformer_blocks.parameters())
        file=OUT/(tag+'.npy')
        np.save(file,y.cpu().numpy())
        report=dict(mode=mode,case=case,seed=seed,checkpoint=SHA,setup_s=setup,denoise_s=elapsed,
                    timesteps=scheduler.timesteps.cpu().tolist(),shift=5,guidance=6,rows=rows,device='mps',
                    sha256=hashlib.sha256(file.read_bytes()).hexdigest(),fallback='0',calls=dict(active.counts) if active else {})
        file.with_suffix('.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
        print('complete',tag,elapsed,report['sha256'],flush=True)


if __name__=='__main__':
    run(sys.argv[1],sys.argv[2],int(sys.argv[3]))
