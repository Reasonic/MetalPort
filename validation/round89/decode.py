"""Isolated, untiled VAE decode for a verified generation latent."""
import hashlib
import json
import os
import sys
from time import perf_counter
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from diffusers import AutoencoderKLHunyuanVideo15
from diffusers.pipelines.hunyuan_video1_5.image_processor import HunyuanVideo15ImageProcessor
from fetch import DEST,OUT


@torch.inference_mode()
def run(tag):
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    torch.mps.set_per_process_memory_fraction(.72)
    torch.set_num_threads(4)
    path=OUT/(tag+'.npy')
    info=json.loads(path.with_suffix('.json').read_bytes())
    assert hashlib.sha256(path.read_bytes()).hexdigest()==info['sha256']
    files=json.loads((OUT/'vae-files.json').read_bytes())
    assert len(files)==2
    for name,entry in files.items():
        assert (DEST/name).stat().st_size==entry['size']
    start=perf_counter()
    vae,report=AutoencoderKLHunyuanVideo15.from_pretrained(DEST/'vae',local_files_only=True,torch_dtype=torch.float16,
                                      low_cpu_mem_usage=True,use_safetensors=True,output_loading_info=True)
    assert not any(report.values()),report
    vae=vae.eval().to('mps')
    assert not vae.use_tiling and all(p.is_mps for p in vae.parameters())
    z=torch.from_numpy(np.load(path,allow_pickle=False)).to('mps',dtype=vae.dtype)
    sync=torch.mps.synchronize
    sync()
    setup=perf_counter()-start
    print('VAE loaded',setup,torch.mps.driver_allocated_memory(),flush=True)
    start=perf_counter()
    raw=vae.decode(z/vae.config.scaling_factor,return_dict=False)[0]
    sync()
    elapsed=perf_counter()-start
    assert raw.is_mps and raw.dtype==torch.float16 and torch.isfinite(raw).all()
    processor=HunyuanVideo15ImageProcessor(vae_scale_factor=vae.spatial_compression_ratio)
    frames=processor.postprocess_video(raw,output_type='np')[0]
    h,w,n,_=map(int,info['case'].split('x'))
    assert frames.shape==(n,h,w,3) and np.isfinite(frames).all()
    assert frames.min()>=0 and frames.max()<=1
    folder=OUT/tag
    folder.mkdir(exist_ok=True)
    pixels=np.rint(255*frames).astype(np.uint8)
    for i,frame in enumerate(pixels):
        Image.fromarray(frame).save(folder/f'{i}.png')
    result=dict(input_sha256=info['sha256'],device='mps',dtype='float16',tiled=False,setup_s=setup,decode_s=elapsed,
                shape=list(frames.shape),pixels_sha256=hashlib.sha256(pixels.tobytes()).hexdigest(),
                clipped=float(((frames==0)|(frames==1)).mean()),
                motion=[float(x) for x in np.abs(np.diff(frames,axis=0)).mean((1,2,3))],
                frame_std=[float(x) for x in frames.std((1,2,3))])
    print('decode',elapsed,'motion',np.mean(result['motion']),flush=True)
    (folder/'decode.json').write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')


if __name__=='__main__':
    run(sys.argv[1])
