"""Diagnose which native expression can serve as a correct timed control."""
from pathlib import Path
import json
import os
import torch

assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
summary=[]
with torch.inference_mode():
    for n in (65,4097,1048576,1048587):
        u=torch.arange(n,dtype=torch.float32)
        extra=(-n)%64
        ref=torch.nn.functional.pad(u,(0,extra),value=-.25)
        ref2=ref.view(-1,64).flip(1).flatten()[:n]
        x=u.to('mps')
        a=torch.nn.functional.pad(x,(0,extra),value=-.25)
        b=torch.cat((x,x.new_full((extra,),-.25)))
        for method,t in [('pad',a),('cat',b)]:
            rev=t.view(-1,64).flip(1).flatten()[:n]
            indexed=t.view(-1,64).index_select(1,torch.arange(63,-1,-1,device='mps')).flatten()[:n]
            summary.append(dict(n=n,method=method,fill_errors=int((t.cpu()!=ref).sum()),
                flip_errors=int((rev.cpu()!=ref2).sum()),indexed_errors=int((indexed.cpu()!=ref2).sum())))
print(summary)
(Path(__file__).resolve().parents[2]/'outputs/round44/control.json').write_text(json.dumps(summary))
