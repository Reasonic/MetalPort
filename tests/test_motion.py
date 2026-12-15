"""CPU oracles independent of MetalPort's motion implementations."""
import tempfile
from pathlib import Path
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

from metalport.compat import run_script
from metalport.extensions import extension, fingerprint
from metalport.motion import adaptive_separable, cost_volume, Correlation10
from metalport.runtime import Unsupported, session


class TestMotion(unittest.TestCase):
    def test_cost_volume(self):
        rng = torch.Generator().manual_seed(9)
        a,b = torch.randn(2,2,7,7,9,generator=rng).unbind(0)
        with session("cpu"):
            for radius, stride, dilation in [(4,1,1),(3,2,2),(10,1,2),(2,2,1),(0,1,1)]:
                k = 2*radius+1
                blocks = F.unfold(b,k,dilation=dilation,padding=radius*dilation,stride=stride)
                centers = a[...,::stride,::stride]
                expected = (centers.flatten(2)[:,:,None]*blocks.reshape(2,7,k*k,-1)).mean(1)
                actual = cost_volume(a,b,radius,stride,dilation)
                torch.testing.assert_close(actual,expected.reshape(2,k*k,*centers.shape[-2:]))
                if radius == 10:
                    torch.testing.assert_close(Correlation10()(a,b),actual)

    def test_adaptive_filter(self):
        rng = torch.Generator().manual_seed(107)
        with session("cpu"):
            for n,c,h,w,kh,kw in [(2,3,5,7,3,5),(1,3,11,56,51,51),(1,1,7,2,1,1)]:
                a = torch.randn(n,c,h+kh-1,w+kw-1,generator=rng)
                v = torch.randn(n,kh,h,w,generator=rng).softmax(1)
                u = torch.randn(n,kw,h,w,generator=rng).softmax(1)
                out = adaptive_separable(a,v,u)
                patches = F.unfold(a.double(),(kh,kw)).view(n,c,kh,kw,h,w)
                full = v.double()[:,:,None]*u.double()[:,None,:]
                ref = (patches*full[:,None]).sum((2,3))
                torch.testing.assert_close(out,ref.float(),rtol=1e-5,atol=2e-6)

    def test_guardrails(self):
        a = torch.ones(1,2,3,4)
        with session("cpu"):
            for args in [(a,a,1,0),(a,a,-1),(a,a,2,1,0),(a,a[:,:,:1],2)]:
                with self.assertRaises(ValueError):
                    cost_volume(*args)
            with self.assertRaises(Unsupported):
                cost_volume(a.half(),a.half(),1)
            with self.assertRaises(ValueError):
                adaptive_separable(a,a,a)

    def test_unknown_kernel(self):
        a = "import cupy\nfn = cupy.RawKernel('x', 'y')\n"
        self.assertIsNone(extension(a))
        self.assertEqual(fingerprint(a),fingerprint("# header\n"+a+"# comment\n"))
        self.assertNotEqual(fingerprint(a),fingerprint(a.replace("'x'", "'z'")))


class TestAutomatic(unittest.TestCase):
    def test_hub(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            with patch.object(torch.serialization,"location_tag",return_value="cuda:0"):
                torch.save({"w":torch.ones(1)}, root/"file.pt")
            script = root/"demo.py"
            script.write_text("""from pathlib import Path
from torch.hub import load_state_dict_from_url as read
from torch.utils.model_zoo import load_url
folder = str(Path(__file__).parent)
assert read('https://invalid.invalid/file.pt',folder,weights_only=True)['w'].item()==1
assert load_url('https://invalid.invalid/file.pt',folder,'cuda',weights_only=True)['w'].item()==1
""")
            self.assertEqual(run_script(script,[],"cpu")["calls"]["hub_load"],2)

    def test_autocast_and_seed(self):
        state = torch.get_rng_state()
        self.addCleanup(torch.set_rng_state,state)
        with tempfile.TemporaryDirectory() as folder:
            script = Path(folder)/"demo.py"
            script.write_text("""import torch
from torch.cuda.amp import autocast as old
torch.cuda.manual_seed(23)
x=torch.randn(4,4,device='cuda')
torch.cuda.manual_seed_all(23)
assert torch.equal(x,torch.randn_like(x))
with torch.amp.autocast('cuda',dtype=torch.bfloat16):
    assert (x @ x).dtype == torch.bfloat16
    with old(enabled=False):
        assert (x @ x).dtype == torch.float32
with torch.autocast(device_type='cpu',dtype=torch.bfloat16):
    assert (x @ x).dtype == torch.bfloat16
assert not torch.is_autocast_enabled('cpu')
""")
            calls = run_script(script,[],"cpu")["calls"]
            self.assertEqual(calls["cuda_seed"],2)
            self.assertEqual(calls["autocast/cpu"],2)
