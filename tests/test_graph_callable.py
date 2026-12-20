"""Use the unmodified graphed-callable spelling through both script adapters."""

import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from metalport.compat import run_script
from metalport.compiler import use_compiler
from metalport.graph import make_graphed_callables
from metalport.runtime import Unsupported

SCRIPT = """import torch as t
class Norm(t.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer('weight', t.arange(8,device='cuda',dtype=t.float32)+1)

    def forward(self,x):
        return t.nn.functional.layer_norm(x,(8,),weight=self.weight)

def gate(x):
    return t.nn.functional.silu(x) * x

x=t.zeros((3,8),device='cuda')
m=Norm().eval()
first, second=t.cuda.make_graphed_callables((m,gate),((x,),(x,)),num_warmup_iters=1)
assert first is m
for i in range(4):
    data=(t.arange(24,device='cuda').float().reshape(3,8)+i).sin()
    a=t.nn.functional.layer_norm(data,(8,),weight=m.weight)
    assert t.equal(second(first(data)),gate(a))
"""


@unittest.skipUnless(torch.backends.mps.is_available(), "requires MPS")
class Callables(unittest.TestCase):
    @torch.inference_mode()
    def test_new_values_and_structure(self):
        x = torch.arange(32, device="mps", dtype=torch.float32).view(4, 8)

        class Block(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.weight = torch.nn.Parameter(torch.eye(8, device="mps"))

            def forward(self, x, d):
                a = x @ self.weight + d["offset"]
                return {"features": (a, a.amax(-1))}

        m = Block().eval()
        original = m.forward
        f = make_graphed_callables(m, (x, {"offset": x.clone()}))
        self.assertIs(f, m)
        self.assertNotEqual(original, m.forward)
        m.weight.mul_(2)
        with patch.object(Block, "forward", side_effect=AssertionError):
            y = f(x, {"offset": x + 4})
            self.assertTrue(torch.equal(y["features"][0], x * 3 + 4))
        for args in (
            (x, x),
            (x, {"wrong": x}),
            (x[1:], {"offset": x}),
            (x, {"offset": x}),
        ):
            with self.assertRaises(Unsupported):
                f(*args)
        m.train()
        with self.assertRaises(Unsupported):
            m(x, {"offset": x.clone()})
        m.eval()
        m.weight = torch.nn.Parameter(m.weight.clone())
        with self.assertRaises(Unsupported):
            m(x, {"offset": x.clone()})

    @torch.inference_mode()
    def test_no_partial_install(self):
        layer = torch.nn.Linear(8, 8, device="mps").eval()
        prior = layer.forward
        x = torch.ones(2, 8, device="mps")
        with self.assertRaises(Unsupported):
            make_graphed_callables((layer, lambda x: x + 1), ((x,), (x.cpu(),)))
        self.assertEqual(layer.forward, prior)
        with self.assertRaises(Unsupported):
            make_graphed_callables((layer, layer), ((x,), (x,)))
        with self.assertRaises(Unsupported):
            make_graphed_callables(layer, (x,), pool=object())
        self.assertEqual(layer.forward, prior)

    def test_unchanged_source(self):
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict(os.environ, {"METALPORT_MPS_GRAPH": "1"}),
        ):
            path = Path(tmp) / "model.py"
            path.write_text(SCRIPT)
            with use_compiler():
                for mode in ("source", "dynamic"):
                    result = run_script(path, [], placement=mode)
                    self.assertEqual(
                        result["calls"]["cuda_graph/make_graphed_callables"], 1
                    )
                    self.assertNotIn("cuda_graph/eager", result["calls"])

    @torch.inference_mode()
    def test_nested_output_hook(self):
        layer = torch.nn.Sequential(torch.nn.ReLU()).eval()
        x = torch.arange(12, device="mps", dtype=torch.float32)
        handle = layer[0].register_forward_hook(
            lambda module, args, result: result.square() + 2
        )
        f = make_graphed_callables(layer, (x,))
        self.assertTrue(torch.equal(f(x + 1), (x + 1).square() + 2))
        handle.remove()
        with self.assertRaises(Unsupported):
            f(x)
