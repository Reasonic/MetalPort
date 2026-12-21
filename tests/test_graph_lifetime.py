"""Control flow, storage ownership and ordered mutations on MPS."""

import gc
import unittest
import weakref
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import torch

import metalport
from metalport.graph import (
    capture,
    capture_dynamic,
    capture_in_pool,
    capture_with_backend,
    cond,
    graph,
    graph_pool_handle,
    replay_transaction,
)
from metalport.graph_commands import CommandGraph
from metalport.graph_control import capture_control
from metalport.queue_bridge import _REVISION
from metalport.runtime import Unsupported


class Route(torch.nn.Module):
    def forward(self, a, b, x):
        def inner(p, t):
            return torch.cond(p, lambda z: z + 1, lambda z: z.square(), (t,))

        return torch.cond(a, inner, lambda p, t: -t, (b, x))


class Update(torch.nn.Module):
    def forward(self, state, x, flag):
        out = torch.cond(flag, lambda t, y: t + y, lambda t, y: t - y, (state, x))
        state.copy_(out)
        return out.square()


class ReturnViews(torch.nn.Module):
    def forward(self, state, x, flag):
        state.add_(x)
        return state, state[1:], state[:-1]


class ReadAfterWrite(torch.nn.Module):
    def forward(self, state, x, ids):
        state.add_(x)
        return state.index_select(0, ids)


@unittest.skipUnless(torch.backends.mps.is_available(), "MPS required")
class Lifetime(unittest.TestCase):
    @torch.inference_mode()
    def test_nested_export(self):
        p, q = (torch.tensor(i, device="mps") for i in (True, False))
        model = Route().eval()
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            x = torch.arange(32, device="mps", dtype=dtype)
            g, y = capture_control(model, (p, q, x))
            ptr = y.data_ptr()
            with (
                patch.object(model, "forward", side_effect=AssertionError("re-entry")),
                patch.object(
                    torch.Tensor, "item", side_effect=AssertionError("host predicate")
                ),
            ):
                for i in range(12):
                    p.fill_(bool(i & 1))
                    q.fill_(bool(i & 2))
                    x.add_(1)
                    # Eager MPS pow on 2.9 can differ by one BF16 step.
                    # Require the correctly rounded independent square.
                    cpu = torch.arange(32, dtype=torch.float32) + i + 1
                    ref = (cpu + 1 if i & 2 else cpu.square()) if i & 1 else -cpu
                    g.replay()
                    self.assertEqual(ptr, y.data_ptr())
                    self.assertTrue(torch.equal(y.cpu(), ref.to(dtype)))
            g.reset()

    @torch.inference_mode()
    def test_multiple_results_and_thresholds(self):
        class Pair(torch.nn.Module):
            def forward(self, x):
                a, b = torch.cond(
                    (x > 0.5).any(),
                    lambda t: (t + 2, t - 1),
                    lambda t: (-t, t + 1),
                    (x,),
                )
                return a, b, a + b

        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            x = torch.zeros(16, device="mps", dtype=dtype)
            g, (a, b, total) = capture_control(Pair().eval(), (x,))
            for v in (-2, 0.5, 1, 3, 0):
                x[0].fill_(v)
                g.replay()
                left, right = (x + 2, x - 1) if v > 0.5 else (-x, x + 1)
                for actual, want in zip((a, b, total), (left, right, left + right)):
                    self.assertTrue(torch.equal(actual, want))
            g.reset()
            g, ys = capture(
                lambda: ((x < 0.5).any(), (x <= 0.5).all(), (x >= 0.5).any())
            )
            for v in (-2, 0.5, 1):
                x.fill_(v)
                g.replay()
                self.assertEqual([bool(y) for y in ys], [v < 0.5, v <= 0.5, v >= 0.5])
            g.reset()

    @torch.inference_mode()
    def test_pool_shape_change(self):
        class Two(torch.nn.Module):
            def forward(self, a, b, x):
                a.add_(x)
                b.sub_(x)
                return a + b

        pool = graph_pool_handle()
        n = torch.export.Dim("n", min=2, max=256)
        args = tuple(torch.ones(8, device="mps") for _ in range(3))
        g = capture_dynamic(
            Two().eval(), args, ({0: n},) * 3, mutable_inputs=(0, 1), pool=pool
        )
        for length in (2, 2, 256, 3, 3, 64, 64):
            buf = torch.arange(3 * length, dtype=torch.float32, device="mps")
            a, b, x = buf.split(length)
            u, v = a.clone(), b.clone()
            out = g.replay(a, b, x)
            self.assertTrue(torch.equal(out, u + v))
            self.assertTrue(torch.equal(a, u + x) and torch.equal(b, v - x))
            self.assertEqual(pool.stage_bytes, 2 * a.nbytes)
        self.assertEqual(pool.stage_reuses, 6)
        with self.assertRaises(Unsupported):
            g.replay(a, buf[1:65], x)
        with self.assertRaises(Unsupported):
            g.replay(a, a, x)
        g.reset()
        with self.assertRaises(Unsupported):
            g.replay(a, b, x)

    @torch.inference_mode()
    def test_tensor_predicate(self):
        x = torch.zeros(16, device="mps")
        g, y = capture(lambda: cond((x == 0).all(), lambda t: t + 4, torch.neg, (x,)))
        with patch.object(
            torch.Tensor, "item", side_effect=AssertionError("host gate")
        ):
            for i in range(8):
                x[-1].fill_(i % 2)
                g.replay()
                self.assertTrue(torch.equal(y, -x if i % 2 else x + 4))
        g.reset()

    @torch.inference_mode()
    def test_stateful_pool_growth_and_recapture(self):
        pool = graph_pool_handle()
        weak = weakref.ref(pool)
        flag = torch.tensor(True, device="mps")
        x = torch.ones(128, device="mps")
        y = torch.ones(4096, device="mps")

        def step(t):
            v = cond(flag, lambda a: a + 2, lambda a: a - 1, (t,))
            t.copy_(v)
            return v

        a, out = capture_in_pool(pool, "mpsgraph", step, x)
        first = pool.scratch_bytes
        b, out2 = capture_in_pool(pool, "mpsgraph", step, y)
        self.assertGreaterEqual(first, x.nbytes)
        self.assertGreater(pool.scratch_bytes, first)
        grown = pool.scratch_bytes
        for i in range(6):
            flag.fill_(True)
            a.replay()
            flag.fill_(False)
            b.replay()
            self.assertTrue(torch.equal(out, x) and torch.equal(out2, y))
            self.assertEqual(x[0].item(), 1 + (i + 1) * 2)
            self.assertEqual(y[0].item(), -i)
        b.reset()
        b.reset()
        with self.assertRaises(Unsupported):
            b.pool()
        with graph(b, pool=pool):
            y.add_(y)
        self.assertEqual(pool.scratch_bytes, grown)
        b.replay()
        self.assertEqual(y[0].item(), -10)
        self.assertEqual(out2[0].item(), -5)
        del pool
        a.reset()
        self.assertIsNotNone(weak())
        b.reset()
        gc.collect()
        self.assertIsNone(weak())

    @torch.inference_mode()
    def test_rejected_conditional_never_leaves_a_capture(self):
        x = torch.ones(16, device="mps")
        p = torch.tensor(True, device="mps")
        other = x.clone()
        for fn in (
            lambda t: t.add_(1),
            lambda t: t + other,
            lambda t: t,
            lambda t: torch.rand_like(t),
            lambda t: t[:3],
        ):
            with self.assertRaises(Unsupported):
                capture(lambda: cond(p, fn, lambda t: -t, (x,)))
            self.assertTrue(torch.equal(x, other))
        with self.assertRaises(Unsupported):
            capture(lambda: cond(x, torch.sin, torch.cos, (x,)))
        escaped = []

        def save(t):
            escaped.append(t + 1)
            return escaped[-1]

        with self.assertRaises(Unsupported):
            capture(lambda: cond(p, save, torch.neg, (x,)) + escaped[0])

        def save_view(t):
            escaped.append(t.view(16))
            return t + 1

        with self.assertRaisesRegex(Unsupported, "view escaped"):
            capture(lambda: cond(p, save_view, torch.neg, (x,)) + escaped[-1])
        with self.assertRaises(Unsupported):
            capture(lambda: cond(p, lambda t: t.view(16), torch.neg, (x,)))

    @torch.inference_mode()
    def test_pooled_aliases_and_lifetime(self):
        pool = graph_pool_handle()
        weak = weakref.ref(pool)
        buf = torch.arange(16, device="mps", dtype=torch.float32)
        t, x = buf[8:], buf[:8]
        flag = torch.tensor(True, device="mps")
        args = (t, x, flag)

        def build(m):
            return capture_dynamic(
                m.eval(), args, ({}, {}, {}), mutable_inputs=(0,), pool=pool
            )

        a, b = build(Update()), build(Update())
        old = a.replay(*args)
        self.assertEqual(pool.stage_bytes, t.nbytes)
        want = t.clone()
        self.assertTrue(torch.equal(b.replay(t, x, ~flag), (want - x).square()))
        self.assertEqual(pool.stage_reuses, 1)
        self.assertTrue(torch.equal(old, want.square()))
        snap = buf.clone()
        for bad in (t, buf[1:9], buf.view(torch.int32)[1:9].view(torch.float32)):
            with self.assertRaises(Unsupported):
                a.replay(t, bad, flag)
            self.assertTrue(torch.equal(snap, buf))
        v = build(ReturnViews())
        state, right, left = v.replay(*args)
        self.assertEqual(pool.stage_bytes, 0)
        state[2].fill_(89)
        self.assertEqual(right[1].item(), 89)
        self.assertEqual(left[2].item(), 89)
        self.assertNotEqual(t[2].item(), 89)
        a.replay(*args)
        b.replay(*args)
        self.assertEqual(left[2].item(), 89)
        v.reset()
        del build
        pool = None
        a.reset()
        self.assertIsNotNone(weak())
        b.reset()
        gc.collect()
        self.assertIsNone(weak())

    @torch.inference_mode()
    def test_transaction_and_failed_replay(self):
        pool = graph_pool_handle()
        x = torch.ones(16, device="mps")
        t = torch.zeros_like(x)
        ids = torch.arange(3, device="mps")
        flag = torch.tensor(True, device="mps")
        g = capture_dynamic(
            Update().eval(), (t, x, flag), ({}, {}, {}), mutable_inputs=(0,), pool=pool
        )
        h = capture_dynamic(
            ReadAfterWrite().eval(),
            (t, x, ids),
            ({}, {}, {}),
            mutable_inputs=(0,),
            pool=pool,
        )
        with self.assertRaises(Unsupported), replay_transaction():
            g.replay(t, x, flag)
            h.replay(t, x, ids)
            g.replay(t, x, flag)
            h.replay(t, x, ids + 16)
        self.assertTrue(torch.equal(t, torch.zeros_like(t)))
        self.assertEqual((g.replays, h.replays), (0, 0))
        self.assertEqual(pool.stage_bytes, 0)
        self.assertTrue(torch.equal(h.replay(t, x, ids), x[:3]))
        with ThreadPoolExecutor(max_workers=1) as worker:
            with self.assertRaises(Unsupported):
                worker.submit(g.reset).result()
        b = capture_dynamic(
            Update().eval(), (t, x, flag), ({}, {}, {}), mutable_inputs=(0,), pool=pool
        )
        with patch.object(g, "program", side_effect=lambda *args: b.replay(t, x, flag)):
            with self.assertRaisesRegex(Unsupported, "pool is already in use"):
                g.replay(t, x, flag)
        self.assertEqual(pool.stage_bytes, 0)
        self.assertTrue(torch.equal(g.replay(t, x, ~flag), torch.zeros_like(t)))

    @unittest.skipUnless(
        torch.version.git_version == _REVISION, "verified queue bridge"
    )
    @torch.inference_mode()
    def test_alias_dependencies_and_declared_writes(self):
        from metalport.streams import NativeQueue

        with metalport.enable("mps", native_streams=True) as session:
            root = session.default_queue()
            a, b = session.new_stream(), session.new_stream()
            x = torch.arange(32, device="mps", dtype=torch.float32)
            state = x.clone()
            other = x.clone()
            flag = torch.tensor(True, device="mps")
            z = torch.empty_like(x)
            g, _ = capture_with_backend("aten", lambda: state.add_(2))
            plan = CommandGraph(b)
            for writes in ((), (state, state), (state.detach(),)):
                with self.assertRaises(Unsupported):
                    plan.launch(g, writes=writes)
            with self.assertRaises(Unsupported):
                plan.select(x, flag, x, other)
            plan.select(state, flag, x, other).launch(g, stream=a, writes=(state,))
            plan.copy(z[2:24], state[3:25], stream=root).zero(state[16:], stream=b)
            self.assertEqual(plan.dependencies, ((), (0,), (0, 1), (1, 2)))
            snapshots = []
            with (
                patch.object(
                    torch.mps, "synchronize", side_effect=AssertionError("global wait")
                ),
                patch.object(
                    NativeQueue, "synchronize", side_effect=AssertionError("host wait")
                ),
            ):
                for i in range(24):
                    flag.fill_(bool(i % 2))
                    x.fill_(i)
                    other.fill_(-i)
                    root.wait_event(plan.replay(wait_for=(root.record_event(),)))
                    snapshots.append(z[2:24].clone())
            plan.reset()
            root.synchronize()
            for i, s in enumerate(snapshots):
                self.assertEqual(s.cpu().tolist(), [2 + (i if i % 2 else -i)] * 22)
            plan.zero(x).launch(g, writes=(state,))
            g.reset()
            with self.assertRaises(Unsupported):
                plan.replay()
            self.assertEqual(x[0].item(), 23)
            plan.reset()

    @torch.inference_mode()
    def test_aborted_capture_and_recapture(self):
        from metalport.graph import CUDAGraph, is_current_stream_capturing
        from metalport.graph_control import capture_choice

        x = torch.ones(8, device="mps")
        flag = torch.tensor(True, device="mps")
        g, pool = CUDAGraph(), graph_pool_handle()

        def repeat(t):
            y = -t
            return y, y

        for fn in (repeat, lambda t: (t + 1,), lambda t: (t + 1, -(t[:4]))):
            with self.assertRaises(Unsupported):
                with graph(g, pool=pool, extended=True):
                    cond(flag, fn, lambda t: (-t, t + 1), (x,))
            self.assertFalse(is_current_stream_capturing())
            with self.assertRaises(Unsupported):
                g.replay()
        with graph(g, pool=pool, extended=True):
            pair = cond(flag, lambda t: (t + 1, -t), lambda t: (t - 1, t + 2), (x,))
        g.replay()
        self.assertTrue(torch.equal(pair[0], x + 1))
        self.assertTrue(torch.equal(pair[1], -x))
        g.reset()
        left, right = torch.nn.ReLU().eval(), torch.nn.Sigmoid().eval()
        h, out = capture_choice(flag, left, right, (x,), pool=pool)
        flag.fill_(False)
        h.replay()
        torch.testing.assert_close(out, torch.sigmoid(x))
        flag.set_(torch.tensor(True, device="mps"))
        with self.assertRaises(Unsupported):
            h.replay()
        h.reset()

    @unittest.skipUnless(
        torch.version.git_version == _REVISION, "verified queue bridge"
    )
    @torch.inference_mode()
    def test_plan_rebind_and_release(self):
        with metalport.enable("mps", native_streams=True) as session:
            root, worker = session.default_queue(), session.new_stream()
            x = torch.arange(16, device="mps", dtype=torch.float32)
            mask = x < 8
            alt = -x
            dst = torch.zeros_like(x)
            z = torch.empty_like(x)
            plan = CommandGraph()
            plan.select(dst, mask, x, alt, stream=worker).copy(z, dst)
            ref = weakref.ref(dst)
            root.wait_event(plan.replay(wait_for=(root.record_event(),)))
            del dst
            self.assertIsNotNone(ref())
            plan.reset()
            gc.collect()
            self.assertIsNone(ref())
            self.assertTrue(torch.equal(z, torch.where(mask, x, alt)))
            plan.zero(x, stream=worker).copy(z, alt)
            z.set_(torch.ones_like(z))
            with self.assertRaisesRegex(Unsupported, "binding changed"):
                plan.replay()
            self.assertEqual(x.sum().item(), 120)
            plan.reset()
