"""Separate Wan 2.2 VAE reconstruction from denoising with a real clip."""
from pathlib import Path
import hashlib
import json
import os
import sys
from time import perf_counter

import torch
import numpy as np
from diffusers import AutoencoderKLWan

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round55'
MODEL=ROOT/'.cache/round51/wan/vae'


@torch.inference_mode()
def run():
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    ref=np.load(ROOT/'outputs/round54/source.npy')
    assert ref.shape==(9,192,320,3)
    digest=hashlib.sha256(ref.tobytes()).hexdigest()
    assert digest==json.loads((ROOT/'outputs/round54/source.json').read_bytes())['frames_sha256']
    x=torch.from_numpy(ref).permute(3,0,1,2)[None].contiguous().to('mps')
    model=AutoencoderKLWan.from_pretrained(MODEL,local_files_only=True,torch_dtype=torch.float32,
                                            use_safetensors=True).eval().to('mps')
    torch.mps.synchronize()
    start=perf_counter()
    z=model.encode(x).latent_dist.mode()
    y=model.decode(z).sample
    torch.mps.synchronize()
    seconds=perf_counter()-start
    assert y.shape==x.shape and y.is_mps and z.is_mps and y.isfinite().all()
    diff=(y.cpu()-x.cpu())/2
    np.save(OUT/'reconstruction.npy',y[0].permute(1,2,3,0).cpu().numpy())
    row=dict(ref=digest,seconds=seconds,device='mps',fallback='0',mae=diff.abs().mean().item(),
             psnr=(-10*torch.log10(diff.square().mean())).item(),
             per_frame_mae=diff.abs().mean((0,1,3,4)).tolist())
    print(row)
    (OUT/'reconstruction.json').write_text(json.dumps(row,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    run()
