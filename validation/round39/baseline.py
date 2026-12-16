import json
import os
from pathlib import Path
import torch
import metalport
here=Path(__file__).resolve().parent
root=here.parents[1]
assert Path(metalport.__file__).resolve().parent==root/'.cache/round39/before/metalport'
assert os.environ['PYTORCH_ENABLE_MPS_FALLBACK']=='0'
with metalport.enable('mps',root=here,placement='source'):
    import backend
    from metalport.fp8 import encode
    x=encode(torch.ones(16,16,device='mps'))
    s=torch.ones(1,device='mps')
    try:
        backend.project(x,x,s,s)
    except (RuntimeError,NotImplementedError) as e:
        r=dict(error=str(e).splitlines()[0][:200],device='mps')
        print(r)
        (root/'outputs/round39/before.json').write_text(json.dumps(r))
    else:
        raise AssertionError('native support changed')
