import unittest
from unittest.mock import patch
import torch
import metalport
from metalport.graph import capture_with_backend
from metalport.graph_commands import CommandGraph
from metalport.runtime import Unsupported
from metalport.queue_bridge import _REVISION


@unittest.skipUnless(
    torch.version.git_version == _REVISION and torch.backends.mps.is_available(),
    "verified MPS build",
)
class TestCommands(unittest.TestCase):
    @torch.inference_mode()
    def test_cross_stream_ranges(self):
        with metalport.enable("mps", native_streams=True) as session:
            root = session.default_queue()
            a, b = session.new_stream(), session.new_stream()
            src = torch.zeros(32, device="mps")
            x = torch.empty_like(src)
            z = torch.empty_like(src)
            g, y = capture_with_backend("aten", lambda t: t.square() + 1, x)
            plan = CommandGraph()
            plan.zero(x[16:], stream=a).copy(x[:16], src[:16], stream=b)
            plan.launch(g, stream=root).copy(z, y, stream=a)
            self.assertEqual(plan.dependencies, ((), (), (0, 1), (2,)))
            snapshots = []
            with patch.object(
                torch.mps, "synchronize", side_effect=AssertionError("host fence")
            ):
                for i in range(24):
                    src.fill_(i)
                    done = plan.replay(wait_for=(root.record_event(),))
                    root.wait_event(done)
                    snapshots.append(z.clone())
            plan.reset()
            root.synchronize()
            for i, s in enumerate(snapshots):
                self.assertEqual(s.cpu().tolist(), [i * i + 1] * 16 + [1] * 16)
            g.reset()

    @torch.inference_mode()
    def test_reject_before_submit(self):
        with metalport.enable("mps", native_streams=True):
            x = torch.ones(33, device="mps")
            plan = CommandGraph()
            with self.assertRaises(Unsupported):
                plan.copy(x[1:], x[:-1])
            with self.assertRaises(Unsupported):
                plan.zero(x[::2])
            g, _ = capture_with_backend("aten", torch.sin, x)
            plan.zero(x).launch(g)
            g.reset()
            with self.assertRaises(Unsupported):
                plan.replay()
            self.assertEqual(x.cpu().sum().item(), 33)
            plan.reset()

    @torch.inference_mode()
    def test_wheel_attention(self):
        from metalport.compiler.wheel_attention import run

        with metalport.enable("mps") as session:
            for n in (1, 8, 9, 31, 32, 65):
                q = torch.randn(2, n, 4, 64, device="mps").transpose(1, 2)
                k, v = torch.randn(2, 2, 4, 97, 64, device="mps").unbind()
                m = torch.randn(1, 1, n, 97, device="mps")
                m[0, 0, -1] = -torch.inf
                default = torch.get_default_dtype()
                try:
                    torch.set_default_dtype(torch.float16)
                    y = run(q, k, v, m, 0.125)
                finally:
                    torch.set_default_dtype(default)
                self.assertEqual(y.dtype, q.dtype)
                ref = torch.nn.functional.scaled_dot_product_attention(q, k, v, m)
                self.assertTrue(torch.equal(y, ref), n)
            self.assertEqual(session.counts["compiler/direct_metal_sdpa"], 6)
            self.assertIsNone(run(q, k, v, None, 0.125))
