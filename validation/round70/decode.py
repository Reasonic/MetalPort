"""Decode saved Wan latents separately so the transformer need not remain resident."""
from pathlib import Path
from time import perf_counter
import hashlib
import json
import os
import sys

import numpy as np
import torch
from PIL import Image
from diffusers import AutoencoderKLWan

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round70'
sys.path.insert(1,str(ROOT/'validation/round51'))
from fetch import verify,LOCK,BASE


@torch.inference_mode()
def decode(tag,device):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0' and device in ('cpu','mps')
    if device=='mps':
        torch.mps.set_per_process_memory_fraction(0.70)
    else:
        torch.set_num_threads(6)
    sync=torch.mps.synchronize if device=='mps' else lambda:None
    p=OUT/(tag+'.npy')
    assert hashlib.sha256(p.read_bytes()).hexdigest()==json.loads(p.with_suffix('.json').read_bytes())['sha256']
    for name,ref in LOCK['files'].items():
        if name.startswith('vae/'):
            verify(BASE/name,ref)
    vae=AutoencoderKLWan.from_pretrained(BASE/'vae',local_files_only=True,torch_dtype=torch.float32,
                                         use_safetensors=True,low_cpu_mem_usage=True).eval().to(device)
    if device=='mps':
        vae.enable_tiling(tile_sample_min_height=224,tile_sample_min_width=352,
                          tile_sample_stride_height=192,tile_sample_stride_width=320)
    z=torch.from_numpy(np.load(p,allow_pickle=False)).to(device)
    def vector(v):
        return torch.tensor(v).view(1,vae.config.z_dim,1,1,1).to(z)
    sync()
    t=perf_counter()
    raw=vae.decode(z/(1./vector(vae.config.latents_std))+vector(vae.config.latents_mean),return_dict=False)[0]
    sync()
    elapsed=perf_counter()-t
    assert raw.device.type==device and raw.dtype==torch.float32
    frames=(raw/2+.5).clamp(0,1).transpose(1,2).cpu().contiguous().numpy()
    h,w,n,_=map(int,tag.split('-')[0].split('x'))
    assert frames.shape==(1,n,3,h,w) and np.isfinite(frames).all()
    label=tag+'-'+device
    np.save(OUT/(label+'.npy'),frames)
    for i in (0,n//2,n-1):
        Image.fromarray(np.rint(255*frames[0,i].transpose(1,2,0)).astype('uint8')).save(OUT/f'{label}-{i}.png')
    info=dict(device=device,tiled=device=='mps',seconds=elapsed,shape=list(frames.shape),
              sha256=hashlib.sha256((OUT/(label+'.npy')).read_bytes()).hexdigest(),
              clipped=float(((frames==0)|(frames==1)).mean()),motion=float(np.abs(np.diff(frames,axis=1)).mean()))
    print(info)
    (OUT/(label+'.json')).write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    decode(*sys.argv[1:])
