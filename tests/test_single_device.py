import tempfile
import unittest
from unittest.mock import patch
from pathlib import Path
from metalport.compat import run_script
from metalport.runtime import Unsupported


class SingleDevice(unittest.TestCase):
    def demo(self, body, mode):
        with tempfile.TemporaryDirectory() as d:
            script = Path(d)/"demo.py"
            script.write_text("import torch\nfrom torch import nn\nfrom torch.cuda import ipc_collect\n"+body)
            return run_script(script, [], "cpu",placement=mode)

    def test_single_and_state(self):
        for mode in ("source","dynamic"):
            result=self.demo("""
m = nn.Linear(3,2)
wrapped = nn.DataParallel(m,device_ids=[0],output_device=0)
assert wrapped.module is m and isinstance(wrapped,nn.DataParallel)
weights = wrapped.state_dict()
assert set(weights)=={"module.bias","module.weight"}
copy = nn.parallel.DataParallel(nn.Linear(3,2))
copy.load_state_dict(weights)
x = torch.ones(2,3).cuda()
torch.testing.assert_close(wrapped(x),copy(x))
ipc_collect()
torch.cuda.empty_cache()
""",mode)
            self.assertEqual(result['calls']['data_parallel/single'],2)
            self.assertEqual(result['calls']['ipc_collect/no_cuda'],1)

    def test_unsupported(self):
        for mode in ("source","dynamic"):
            for kwargs in ("device_ids=[0,1]","device_ids=[1]","output_device=2","device_ids=[None]"):
                with self.assertRaises(Unsupported):
                    self.demo("nn.DataParallel(nn.Identity(),"+kwargs+")",mode)
            with patch("torch.cuda.is_initialized",return_value=True),self.assertRaises(Unsupported):
                self.demo("ipc_collect()",mode)
