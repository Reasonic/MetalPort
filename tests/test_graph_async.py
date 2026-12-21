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

    @torch.inference_mode()
    def test_declared_async_state(self):
        x = torch.ones(256, device="mps")
        g, _ = capture_with_backend("aten", lambda: x.add_(2))
        h, y = capture_with_backend("aten", lambda: torch.randn_like(x))
        h.manual_seed(877)
        original = torch.mps.get_rng_state()
        with metalport.enable("mps", native_streams=True) as session:
            root = session.default_queue()
            a, b = session.new_stream(), session.new_stream()
            with self.assertRaises(Unsupported):
                g.replay_async(a, writes=(x.clone(),))
            draws = []
            with (
                patch.object(
                    torch.mps,
                    "synchronize",
                    side_effect=AssertionError("unexpected host wait"),
                ),
                patch.object(
                    type(a),
                    "synchronize",
                    side_effect=AssertionError("unexpected queue wait"),
                ),
            ):
                done = root.record_event()
                for i in range(8):
                    done = g.replay_async(a, writes=(x,), wait_for=(done,))
                    done = h.replay_async(b, wait_for=(done,))
                    root.wait_event(done)
                    draws.append(y.clone())
                    done = root.record_event()
                    a, b = b, a
            root.synchronize()
            self.assertTrue(torch.equal(x, torch.full_like(x, 17)))
            self.assertTrue(torch.equal(original, torch.mps.get_rng_state()))
            for net, declared in ((g, (x,)), (h, ())):
                launch = net._capture._execute

                def abort(**kw):
                    launch(**kw)
                    raise RuntimeError("injected")

                with (
                    patch.object(net._capture, "_execute", abort),
                    self.assertRaisesRegex(RuntimeError, "injected"),
                ):
                    net.replay_async(a, writes=declared)
            self.assertTrue(torch.equal(x, torch.full_like(x, 17)))
            h.replay()
            draws.append(y.clone())
            h.manual_seed(877)
            for expected in draws:
                h.replay()
                self.assertTrue(torch.equal(y, expected))
            h.reset()
            g.reset()
