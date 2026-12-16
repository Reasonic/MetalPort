"""Decode just the initial causal frame for a low-memory comparison."""
from pathlib import Path
import sys
import json
import hashlib
import numpy as np

ROOT=Path(__file__).resolve().parents[2]
sys.path.insert(1,str(ROOT/'validation/round70'))
import torch
import os
from PIL import Image
from time import perf_counter
from decode import AutoencoderKLWan,BASE,verify,LOCK

assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
torch.mps.set_per_process_memory_fraction(.70)
for name,ref in LOCK['files'].items():
    if name.startswith('vae/'):
        verify(BASE/name,ref)
vae=AutoencoderKLWan.from_pretrained(BASE/'vae',local_files_only=True,torch_dtype=torch.float32,
                                     use_safetensors=True,low_cpu_mem_usage=True).eval().to('mps')
vae.enable_tiling(tile_sample_min_height=224,tile_sample_min_width=352,
                  tile_sample_stride_height=192,tile_sample_stride_width=320)

OUT=ROOT/'outputs/round75'

for g,mode in [(1,'native'),(2,'native'),(5,'source')]:
    tag=f'384x640x17x20-5-{g}-{mode}'
    src=ROOT/'outputs/round70'/(tag+'.npy')
    record=json.loads(src.with_suffix('.json').read_bytes())
    assert hashlib.sha256(src.read_bytes()).hexdigest()==record['sha256']
    z=torch.from_numpy(np.load(src,allow_pickle=False)[:,:,:1]).contiguous().to('mps')
    def vector(values):
        return torch.tensor(values).view(1,48,1,1,1).to(z)
    with torch.inference_mode():
        torch.mps.synchronize()
        t=perf_counter()
        y=vae.decode(z/(1./vector(vae.config.latents_std))+vector(vae.config.latents_mean),return_dict=False)[0]
        torch.mps.synchronize()
        elapsed=perf_counter()-t
        assert y.is_mps and y.shape==(1,3,1,384,640) and y.isfinite().all()
        y=(y[0,:,0]/2+.5).clamp(0,1).cpu().numpy()
    image=OUT/(tag+'.png')
    Image.fromarray(np.rint(255*y.transpose(1,2,0)).astype('uint8')).save(image)
    info=dict(sha256=hashlib.sha256(image.read_bytes()).hexdigest(),seconds=elapsed,
              clipped=float(((y==0)|(y==1)).mean()),latent=record)
    image.with_suffix('.json').write_text(json.dumps(info,indent=2,allow_nan=False)+'\n')
    print(g,elapsed,info['clipped'],flush=True)
