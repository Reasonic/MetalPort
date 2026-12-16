"""Read available device and communication features without emulating hardware."""
import json
import os
from pathlib import Path
import torch

ROOT=Path(__file__).resolve().parents[2]
assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
info=dict(mps_devices=torch.mps.device_count(),cuda_devices=torch.cuda.device_count(),
          cuda_build=torch.version.cuda,nccl=torch.distributed.is_nccl_available(),
          mps={k:hasattr(torch.mps,k) for k in ('Stream','Graph','MemPool','max_memory_allocated')},
          gloo=torch.distributed.is_gloo_available())
try:
    pinned=torch.empty(16,pin_memory=True)
    info['pinned']=pinned.is_pinned()
except RuntimeError as exc:
    info['pin_error']=str(exc).splitlines()[0][:120]
x=torch.arange(65536,dtype=torch.float32)
for nonblocking in (False,True):
    y=x.to('mps',non_blocking=nonblocking)
    add=y+1
    square=y.square()
    multiply=y*y
    torch.mps.synchronize()
    ref=x.square()
    delta=(square.cpu()-ref).abs()
    info[str(nonblocking)]=dict(upload=torch.equal(x,y.cpu()),add=torch.equal(x+1,add.cpu()),
        square_max_abs=float(delta.max()),square_max_rel=float((delta/ref.clamp_min(1)).max()),
        square_mismatches=int((delta!=0).sum()),multiply=torch.equal(ref,multiply.cpu()))
print(info)
(ROOT/'outputs/round42/capabilities.json').write_text(json.dumps(info))
