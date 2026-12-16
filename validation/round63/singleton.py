"""Isolate the MPS control used for one-lane reversal outside MetalPort."""
import json
import os
from pathlib import Path
import torch
assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
rows=[]
for n in (1,2,128,65537,1048583):
    a=(torch.arange(n)%19-9).float()*.125
    x=a.to('mps')
    padded=torch.nn.functional.pad(x,(0,0),value=-.25).cpu()
    plane=x.view(-1,1)
    flipped=plane.flip(1).flatten().cpu()
    copied=plane.clone().flatten().cpu()
    assert torch.equal(copied,a)
    rows.append(dict(n=n,flip_errors=int((flipped!=a).sum()),pad_errors=int((padded!=a).sum())))
print(rows)
p=Path(__file__).resolve().parents[2]/'outputs/round63/singleton.json'
p.write_text(json.dumps(rows,indent=2)+'\n')
