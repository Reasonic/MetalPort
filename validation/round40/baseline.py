import json
import os
from pathlib import Path
import torch
import metalport

here=Path(__file__).resolve().parent
root=here.parents[1]
assert Path(metalport.__file__).resolve().parent==root/'.cache/round40/before/metalport'
assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
with metalport.enable('mps',root=here,placement='source'):
    import backend
    x=torch.ones(1,3,4,4,device='mps',requires_grad=True)
    grid=torch.zeros(1,2,2,2,device='mps',requires_grad=True)
    y=backend.forward(x,grid,x.new_ones(2,3),x.new_zeros(2),False)
    try:
        y.sum().backward()
    except RuntimeError as e:
        r=dict(error=str(e).splitlines()[0],device=y.device.type,inference=torch.is_inference_mode_enabled())
        print(r)
        (root/'outputs/round40/before.json').write_text(json.dumps(r))
    else:
        raise AssertionError()
