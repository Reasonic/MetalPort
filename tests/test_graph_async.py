"""Native queue handoff between independently captured ATen graphs."""

import unittest
from unittest.mock import patch

import torch
import metalport
from metalport.graph import capture_with_backend
from metalport.runtime import Unsupported
from metalport.queue_bridge import _REVISION


@unittest.skipUnless(
    torch.version.git_version == _REVISION and torch.backends.mps.is_available(),
    "requires native Metal queues",
)
class GraphAsync(unittest.TestCase):
    @torch.inference_mode()
    def test_event_chain(self):
        with metalport.enable("mps", native_streams=True) as session:
            root = session.default_queue()
            a, b = session.new_stream(), session.new_stream()
            x = torch.zeros(64, 64, device="mps")
            w = torch.eye(64, device="mps")
            first, y = capture_with_backend(
                "aten", lambda t, u: (t @ u + 3).relu(), x, w
            )
            second, z = capture_with_backend("aten", lambda t: t.square() - 5, y)
            with patch.object(
                torch.mps, "synchronize", side_effect=AssertionError("host fence")
            ):
                observed = []
                for i in range(24):
                    x.fill_(i)
                    ready = root.record_event()
                    signal = first.replay_async(a, wait_for=(ready,))
                    done = second.replay_async(b, wait_for=(signal,))
                    root.wait_event(done)
                    observed.append(z.clone())
                    a, b = b, a
            root.synchronize()
            for i, actual in enumerate(observed):
                self.assertTrue(
                    torch.equal(actual, torch.full_like(actual, (i + 3) ** 2 - 5))
                )
            first.reset()
            second.reset()

    @torch.inference_mode()
    def test_reject_unsafe(self):
        x = torch.arange(16, device="mps", dtype=torch.float32)
        g, _ = capture_with_backend("aten", torch.sin, x)
        with self.assertRaises(Unsupported):
            g.replay_async()
        with metalport.enable("mps", native_streams=True) as session:
            a = session.new_stream()
            for fn in (lambda: torch.rand_like(x), lambda: x.add_(3)):
                net, _ = capture_with_backend("aten", fn)
                with self.assertRaises(Unsupported):
                    net.replay_async(a)
            with self.assertRaises(Unsupported):
                g.replay_async(a, wait_for=(object(),))
            with self.assertRaises(Unsupported):
                g.replay_async(a, wait_for=[])
            self.assertTrue(
                torch.equal(x, torch.arange(16, device="mps", dtype=x.dtype))
            )
