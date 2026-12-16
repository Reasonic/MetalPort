import os
import tempfile
from pathlib import Path
from unittest.mock import patch
import unittest
import torch
from metalport.compat import run_script

CODE="""import torch
from torch import topk as rank
for dtype in (torch.float32,torch.float16,torch.bfloat16):
    x=torch.tensor([[.25,.5,.25,.25],[.5,.25,.25,.5]],dtype=dtype,device='cuda')
    result=rank(x,3)
    assert result.indices.tolist()==[[1,0,2],[0,3,1]]
    assert torch.equal(result.values, x.gather(1,result.indices))
    assert torch.topk(x,2,largest=False).indices.tolist()==[[0,2],[1,2]]
    assert rank(x.T,1,dim=0).indices.tolist()==[[1,0]]
    assert rank(x,0).values.shape==(2,0)
"""


class Stable(unittest.TestCase):
    def test_rank(self):
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ,METALPORT_STABLE_TOPK='1'):
            p=Path(tmp)/'probe.py'
            p.write_text(CODE)
            for mode in ('source','dynamic'):
                for device in ['cpu']+(['mps'] if torch.backends.mps.is_available() else []):
                    result=run_script(p,[],device,placement=mode)
                    self.assertEqual(result['calls']['topk/stable'],12)
