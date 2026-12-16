"""Show why the eager reader could only run after deleting unrelated experts."""
import json
from pathlib import Path
import torch
from metalport.diffusion import load_block

root=Path(__file__).resolve().parents[2]
with torch.inference_mode():
    with torch.device('meta'):
        experts=torch.nn.ModuleList([torch.nn.Linear(3,2,bias=False) for _ in range(4)]).eval()
    seen=[]
    def read(k):
        seen.append(k)
        return {'0.weight':torch.ones(2,3)}[k]
    try:
        load_block(experts,read,'','cpu',torch.float32)
    except KeyError as exc:
        assert exc.args==('1.weight',) and seen==['0.weight','1.weight']
        (root/'outputs/round68/before.json').write_text(json.dumps(dict(eager_requests=seen))+'\n')
    else:
        raise AssertionError('unexpected lazy path')
