from pathlib import Path
import tempfile
import unittest

import torch

from metalport.compat import run_script
from metalport.placement import _cpu_copy_target


class StateCopy(unittest.TestCase):
    def test_requires_plain_copy(self):
        class Custom(torch.nn.Linear):
            def _load_from_state_dict(self,*args,**kwargs):
                return super()._load_from_state_dict(*args,**kwargs)

        class Extra(torch.nn.Linear):
            def set_extra_state(self,state):
                self.state=state

        layer=torch.nn.Linear(3,2)
        model=torch.nn.Sequential(layer,torch.nn.BatchNorm2d(2))
        self.assertTrue(_cpu_copy_target(model.load_state_dict))
        handle=layer.register_load_state_dict_pre_hook(lambda *a:None)
        self.assertFalse(_cpu_copy_target(model.load_state_dict))
        handle.remove()
        for other in (Custom(3,2), Extra(3,2), torch.nn.Linear(3,2,device='meta')):
            self.assertFalse(_cpu_copy_target(torch.nn.Sequential(other).load_state_dict))
        self.assertFalse(_cpu_copy_target(lambda x:x))

    @unittest.skipUnless(torch.backends.mps.is_available(),'MPS required')
    def test_eval_order_and_mapping(self):
        with tempfile.TemporaryDirectory() as folder:
            entry=Path(folder)/'main.py'
            entry.write_text("""
import torch
from torch import load as read
from pathlib import Path
src=torch.nn.Linear(2,3)
dst=torch.nn.Linear(2,3)
events=[]
def target():
    events.append('target')
    return dst
def weights():
    events.append('weights')
    return Path(__file__).with_suffix('.pt')
torch.save({'weights':src.state_dict()},Path(__file__).with_suffix('.pt'))
target().load_state_dict(read(weights())['weights'])
assert events==['target','weights']
torch.testing.assert_close(src.weight,dst.weight)
assert dst.weight.device.type=='cpu'
moves=[]
def callback(storage,loc):
    moves.append(loc)
    return storage
dst.load_state_dict(read(weights(),map_location=callback)['weights'])
assert moves==['cpu','cpu']
dst.register_load_state_dict_post_hook(lambda *args: events.append('post'))
dst.load_state_dict(read(weights())['weights'])
assert events[-1]=='post'
read=lambda path:{'weights':src.state_dict()}
dst.load_state_dict(read(weights())['weights'])
""")
            for mode in ('source','dynamic'):
                result=run_script(entry,[],'mps',placement=mode)
                self.assertEqual(result['calls']['load/cpu_copy'],1)
                self.assertEqual(result['calls']['load'],3)
