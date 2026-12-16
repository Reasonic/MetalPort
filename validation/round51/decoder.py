"""Independent decoder control with the same FP32 input for both devices."""
from video import MODEL, OUT, AutoencoderKLWan
import torch
import os
import json

assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
with torch.inference_mode():
    vae=AutoencoderKLWan.from_pretrained(MODEL/'vae',local_files_only=True,torch_dtype=torch.float32,
                                         use_safetensors=True,low_cpu_mem_usage=True).eval()
    x=torch.randn(1,48,2,8,10,generator=torch.Generator().manual_seed(175))
    a=vae.decode(x,return_dict=False)[0]
    b=vae.to('mps').decode(x.to('mps'),return_dict=False)[0].cpu()
    assert torch.isfinite(a).all() and torch.isfinite(b).all()
    row=dict(input=list(x.shape),output=list(a.shape),relative_l2=float((a-b).norm()/a.norm()),
             max_abs=float((a-b).abs().max()),mae=float((a-b).abs().mean()))
    print(row)
    (OUT/'decoder.json').write_text(json.dumps(row,indent=2)+'\n')
