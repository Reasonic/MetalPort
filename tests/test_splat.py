"""Forward warp, restricted grid projection, and shared scan contracts."""
from pathlib import Path
import tempfile
import unittest

import torch

from metalport.compat import run_script
from metalport.runtime import Unsupported, session
from metalport.scan import selective_scan_fn
from metalport.splat import deposit, softsplat


def devices():
    return ("cpu", "mps") if torch.backends.mps.is_available() else ("cpu",)


class SplatTests(unittest.TestCase):
    def test_displacements(self):
        # Two contributions to the same destination, one cropped footprint,
        # and isolated invalid coordinates. Both the batch and channel
        # dimensions are nontrivial. Use offset views for the shader inputs.
        x = torch.tensor([1., 4., 3., 5., 7., 11.]).reshape(1, 1, 2, 3)
        f = torch.tensor([[[[.5, -.5, .5], [float("nan"), 0., float("inf")]],
                           [[.5, .5, 0.], [0., 0., 0.]]]])
        want = torch.tensor([[[[1.25, 1.25, 1.5], [1.25, 8.25, 0.]]]])
        for dev in devices():
            with self.subTest(dev=dev), session(dev) as calls:
                inp = x.repeat(3, 3, 1, 1).to(dev)[1:]
                flow = f.repeat(3, 1, 1, 1).to(dev)[1:]
                result = softsplat(inp, flow, None, "sum")
                torch.testing.assert_close(result.cpu(), want.repeat(2, 3, 1, 1))
                self.assertEqual(calls["splat/metal" if dev=="mps" else "splat/scatter"], 1)

    def test_weighted_modes(self):
        for dev in devices():
            with self.subTest(dev=dev), session(dev):
                x = torch.tensor([[[[1., 5., 9.]]]], device=dev)
                flow = torch.tensor([[[[1., 0., 2.]], [[0., 0., 0.]]]], device=dev)
                weights = torch.tensor([[[[1., 3., 8.]]]], device=dev)
                for mode, metric, expected in (("avg", None, 3.), ("linear", weights, 4.),
                        ("soft", weights.log(), 4.), ("soft-addeps", weights.log(), 4.),
                        ("linear-zeroeps", weights, 4.), ("linear-clipeps", weights, 4.)):
                    got = softsplat(x, flow, metric, mode)
                    torch.testing.assert_close(got.cpu().flatten(), torch.tensor([0., expected, 0.]))

    def test_grid_projection(self):
        gen = torch.Generator().manual_seed(108)
        for h,w in [(1,1),(3,7),(29,33)]:
            x = torch.randn(2, 5, w, h, generator=gen).transpose(-1, -2)
            grid = torch.rand(2, h, w, 2, generator=gen)*2.4-1.2
            ref = torch.ops.aten.grid_sampler_2d_backward(x, x, grid, 0, 0, False, [True, False])[0]
            for dev in devices():
                with self.subTest(dev=dev,h=h,w=w), session(dev):
                    out = deposit(x.to(dev), grid.to(dev), normalized=True)
                    torch.testing.assert_close(out.cpu(), ref, atol=2e-5, rtol=1e-5)

    def test_only_direct_input_projection(self):
        code = """import torch
x = torch.ones(1, 1, 2, 2, device='cuda')
g = torch.zeros(1, 2, 2, 2, device='cuda')
y = torch.ops.aten.grid_sampler_2d_backward(x, x, g, 0, 0, False, [True, False])[0]
assert torch.equal(x, y)
"""
        with tempfile.TemporaryDirectory() as d:
            script = Path(d)/'entry.py'
            script.write_text(code)
            for dev in devices():
                for mode in ("source","dynamic"):
                    report = run_script(script, [], dev, placement=mode)
                    self.assertEqual(report["calls"].get("grid_input/metal", 0), int(dev=="mps"))
            # A rebound name must retain the original callable's behavior.
            script.write_text("""import types
f = lambda *args: ('original', None)
torch = types.SimpleNamespace(ops=types.SimpleNamespace(aten=types.SimpleNamespace(grid_sampler_2d_backward=f)))
assert torch.ops.aten.grid_sampler_2d_backward(0,0,0,0,0,False,[True,False])[0] == 'original'
""")
            run_script(script, [], "cpu")

    def test_rejections(self):
        x = torch.ones(1, 1, 3, 4)
        f = torch.zeros(1, 2, 3, 4)
        with session("cpu"):
            for args in [(x, f, None, "soft"), (x, f, x, "avg"),
                         (x, f, x, "linear-unknown"), (x, f[:, :1], None, "sum"),
                         (x.half(), f, None, "sum"), (x, f, f, "soft")]:
                with self.assertRaises(Unsupported):
                    softsplat(*args)

    def test_ungated_shared_state(self):
        gen = torch.Generator().manual_seed(108)
        def rand(*shape):
            return torch.randn(*shape, generator=gen)
        x, dt, a = rand(2, 7, 37), rand(2, 7, 37), -rand(7, 5).abs()
        b, c, d, bias = rand(2, 5, 37), rand(2, 5, 37), rand(7), rand(7)
        with session("cpu"):
            ref = selective_scan_fn(x, dt, a, b[:,None], c[:,None], d,
                                    delta_bias=bias, delta_softplus=True)
            with self.assertRaises(Unsupported):
                selective_scan_fn(x, dt, a, b, c[:,None], d, delta_bias=bias, delta_softplus=True)
        for dev in devices():
            with self.subTest(dev=dev), session(dev):
                out = selective_scan_fn(*(v.to(dev) for v in (x,dt,a,b,c,d)),
                        delta_bias=bias.to(dev), delta_softplus=True, return_last_state=None)
                torch.testing.assert_close(out.cpu(), ref, rtol=2e-5, atol=2e-5)
