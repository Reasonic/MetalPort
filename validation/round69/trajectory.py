"""Continue the FP32 CPU control, then decode in a separate MPS process."""
from pathlib import Path
import hashlib
import json
import os
import sys
from time import perf_counter

from safetensors.torch import save_file,load_file
import torch
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round69'
MODEL=ROOT/'.cache/round51/wan'


def follow(model,scheduler,ctx,z):
    assert z.is_cpu and ctx.is_cpu and z.dtype==ctx.dtype==torch.float32
    times=[]
    stats=[]
    for i,t in enumerate(scheduler.timesteps):
        if i:
            start=perf_counter()
            predictions=[]
            for j,branch in enumerate(('cond','uncond')):
                with model.cache_context(branch):
                    predictions.append(model(hidden_states=z,timestep=torch.ones(1,300)*t,
                        encoder_hidden_states=ctx[j:j+1],return_dict=False)[0])
            cond,neg=predictions
            assert cond.is_cpu and cond.dtype==torch.float32
            z=scheduler.step(neg+5*(cond-neg),t,z,return_dict=False)[0]
            times.append(perf_counter()-start)
        assert torch.isfinite(z).all()
        stats.append([z.mean().item(),z.std().item(),z.abs().max().item()])
        print('CPU step',i,stats[-1],flush=True)
    save_file({'latent':z.contiguous()},str(OUT/'fp32.safetensors'))
    (OUT/'trajectory.json').write_text(json.dumps(dict(stats=stats,remaining_s=times),indent=2)+'\n')


@torch.inference_mode()
def decode(device):
    assert device in ('cpu','mps')
    if device=='cpu':
        torch.set_num_threads(6)
    sync=torch.mps.synchronize if device=='mps' else lambda:None
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    from diffusers import AutoencoderKLWan
    sys.path.insert(1,str(ROOT/'validation/round51'))
    from fetch import verify,LOCK
    from validation.round65.inspect_clip import check
    for name,ref in LOCK['files'].items():
        if name.startswith('vae/'):
            verify(MODEL/name,ref)
    vae=AutoencoderKLWan.from_pretrained(MODEL/'vae',local_files_only=True,torch_dtype=torch.float32,
                                         use_safetensors=True,low_cpu_mem_usage=True).eval().to(device)
    z=load_file(str(OUT/'fp32.safetensors'))['latent'].to(device)
    def vec(a):
        return torch.tensor(a).view(1,vae.config.z_dim,1,1,1).to(z)
    sync()
    start=perf_counter()
    raw=vae.decode(z/(1./vec(vae.config.latents_std))+vec(vae.config.latents_mean),return_dict=False)[0]
    sync()
    elapsed=perf_counter()-start
    assert raw.device.type==device and raw.dtype==torch.float32
    frames=(raw/2+.5).clamp(0,1).transpose(1,2).cpu().contiguous().numpy()
    path=OUT/f'fp32-{device}.npy'
    np.save(path,frames)
    report=dict(sha256=hashlib.sha256(path.read_bytes()).hexdigest(),device=device,vae_s=elapsed)
    path.with_suffix('.json').write_text(json.dumps(report)+'\n')
    report.update(check(path))
    from PIL import Image
    for i in (0,8,16):
        Image.fromarray(np.rint(255*frames[0,i].transpose(1,2,0)).astype('uint8')).save(OUT/f'{device}-{i}.png')
    path.with_suffix('.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(report)


if __name__=='__main__':
    decode(sys.argv[1])
