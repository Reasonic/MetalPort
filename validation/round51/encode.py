"""Reuse the project UMT5-XXL encoder, releasing it before 5B inference."""
from pathlib import Path
import hashlib
import json
import os
from time import perf_counter
import torch
import wan_video
from safetensors.torch import save_file

ROOT=Path(__file__).resolve().parents[2]
OUT=ROOT/'outputs/round51'
PROMPT='A small blue sailboat glides across a sunlit mountain lake, a white sail billows in the breeze, soft ripples in the water, wide cinematic landscape, steady camera.'
NEGATIVE='blur, still image, distortion, text, logo, watermark, flicker'


if __name__=='__main__':
    assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
    f=ROOT/'.cache/wan/text_encoder/model.safetensors'
    with f.open('rb') as stream:
        digest=hashlib.file_digest(stream,'sha256').hexdigest()
    assert digest=='7b8850f1961e1cf8a77cca4c964a358d303f490833c6c087d0cff4b2f99db2af'
    with torch.inference_mode():
        torch.mps.synchronize()
        t=perf_counter()
        embeds=wan_video.encode([PROMPT,NEGATIVE])
        torch.mps.synchronize()
        duration=perf_counter()-t
        assert embeds.is_mps and embeds.shape==(2,512,4096) and embeds.isfinite().all()
        dest=OUT/'context.safetensors'
        save_file({'context':embeds.cpu().contiguous()},str(dest))
        data=dict(text_sha256=digest,context_sha256=hashlib.sha256(dest.read_bytes()).hexdigest(),
                  prompt=PROMPT,negative=NEGATIVE,seconds=duration,device='mps',fallback='0')
        (OUT/'encode.json').write_text(json.dumps(data,indent=2)+'\n')
        print(embeds.shape,duration)
