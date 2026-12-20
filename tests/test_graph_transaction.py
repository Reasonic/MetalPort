"""Check device buffers, variable output sizes and rollback across captured calls."""

import unittest
from unittest.mock import patch

import torch
from torch.export import Dim

from metalport.graph import capture_dynamic, replay_transaction
from metalport.runtime import Unsupported


class Cache(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.register_buffer("slots", torch.zeros(12, 4, device="mps"))

    def forward(self, values, ids):
        self.slots.index_copy_(0, ids, values)
        return self.slots.index_select(0, ids), self.slots[:3]


class Routing(torch.nn.Module):
    def __init__(self):
        super().__init__()
        self.cache = Cache()

    def forward(self, values, mask):
        selected = mask.nonzero().flatten()
        x = values.index_select(0, selected)
        return self.cache(x, selected)


class Draw(torch.nn.Module):
    def forward(self, x, state):
        noise = torch.rand_like(x)
        state.add_(noise)
        return noise


@unittest.skipUnless(torch.backends.mps.is_available(), "requires MPS")
class TransactionTests(unittest.TestCase):
    def setUp(self):
        self.x = torch.arange(16, device="mps", dtype=torch.float32).view(4, 4)
        self.ids = torch.arange(4, device="mps")
        self.n = Dim("rows", min=1, max=10)
        self.shapes = ({0: self.n}, {0: self.n})

    @torch.inference_mode()
    def test_buffer_binding_and_rejection(self):
        x, ids = self.x, self.ids
        m = Cache().eval()
        for names in ((), ["slots"], ("unknown",), ("slots", "slots")):
            with self.assertRaises(Unsupported):
                capture_dynamic(m, (x, ids), self.shapes, mutable_buffers=names)
        ptr = m.slots.data_ptr()
        g = capture_dynamic(
            m, (x, ids), ({}, {}), mutable_buffers=("slots",), state_mode="journal"
        )
        self.assertEqual(ptr, m.slots.data_ptr())
        self.assertFalse(m.slots.count_nonzero())
        with patch.object(m, "forward", side_effect=AssertionError):
            first, view = g.replay(x, ids)
            g.replay(x + 8, ids)
        self.assertTrue(torch.equal(first, x))
        self.assertTrue(torch.equal(view, x[:3]))
        self.assertTrue(torch.equal(m.slots[:4], x + 8))
        with self.assertRaises(Unsupported):
            g.replay(m.slots[:4], ids)
        m.slots = m.slots.clone()
        with self.assertRaises(Unsupported):
            g.replay(x, ids)
        m.register_buffer("other", m.slots[:2])
        with self.assertRaises(Unsupported):
            capture_dynamic(m, (x, ids), self.shapes, mutable_buffers=("slots",))

    @torch.inference_mode()
    def test_compaction_and_rollback(self):
        x = self.x
        for mode in ("staged", "journal"):
            m = Routing().eval()
            f = torch.tensor([True, False, True, True], device="mps")
            g = capture_dynamic(
                m,
                (x, f),
                self.shapes,
                mutable_buffers=("cache.slots",),
                state_mode=mode,
            )
            base = m.cache.slots
            for size, count in ((1, 0), (3, 3), (8, 4), (10, 0), (7, 1)):
                data = (
                    torch.arange(size * 4, device="mps", dtype=torch.float32).reshape(
                        size, 4
                    )
                    + size
                )
                mask = torch.arange(size, device="mps") < count
                expected = base.clone()
                expected[:count] = data[:count]
                out, _ = g.replay(data, mask)
                self.assertTrue(torch.equal(out, data[:count]))
                self.assertTrue(torch.equal(base, expected))
            previous = base.clone()
            with self.assertRaisesRegex(ValueError, "abort"):
                with replay_transaction():
                    g.replay(x, f)
                    g.replay(x + 10, ~f)
                    self.assertTrue(torch.equal(base[1], x[1] + 10))
                    raise ValueError("abort")
            self.assertEqual(g.replays, 5)
            self.assertTrue(torch.equal(base, previous))

    @torch.inference_mode()
    def test_cross_graph_and_overlaps(self):
        x, ids = self.x, self.ids
        m = Cache().eval()
        args = (m, (x, ids), self.shapes)
        g, h = [
            capture_dynamic(*args, mutable_buffers=("slots",), state_mode=k)
            for k in ("staged", "journal")
        ]
        before = m.slots.clone()
        with self.assertRaises(Unsupported):
            with replay_transaction():
                g.replay(x, ids)
                h.replay(x + 1, ids + 2)
                h.replay(x + 2, ids + 1)
                g.replay(x, ids + 9)
        self.assertEqual((g.replays, h.replays), (0, 0))
        self.assertTrue(torch.equal(before, m.slots))
        with replay_transaction():
            data, _ = h.replay(x, ids)
            g.replay(data + 1, ids + 2)
        self.assertTrue(torch.equal(m.slots[2:6], x + 1))
        self.assertEqual((g.replays, h.replays), (1, 1))
        previous = m.slots.clone()
        with self.assertRaisesRegex(Unsupported, "aborted"):
            with replay_transaction():
                g.replay(x, ids)
                with self.assertRaises(Unsupported):
                    h.replay(x, ids + 10)
        self.assertTrue(torch.equal(previous, m.slots))

    @torch.inference_mode()
    def test_state_and_rng(self):
        x, state = self.x, self.x.clone()
        args = (Draw().eval(), (x, state), self.shapes)
        g, h = [
            capture_dynamic(*args, mutable_inputs=(1,), state_mode=k)
            for k in ("journal", "staged")
        ]
        original = torch.mps.get_rng_state()
        self.addCleanup(torch.mps.set_rng_state, original)
        with self.assertRaises(Unsupported):
            g.get_rng_state()
        g.manual_seed(231)
        seed = g.get_rng_state()
        before = state.clone()
        with self.assertRaises(ValueError):
            with replay_transaction():
                ga = g.replay(x, state)
                ha = h.replay(x, state)
                raise ValueError
        self.assertTrue(torch.equal(before, state))
        self.assertTrue(torch.equal(original, torch.mps.get_rng_state()))
        self.assertTrue(torch.equal(seed, g.get_rng_state()))
        with replay_transaction():
            self.assertTrue(torch.equal(ga, g.replay(x, state)))
            self.assertTrue(torch.equal(ha, h.replay(x, state)))
        self.assertFalse(torch.equal(seed, g.get_rng_state()))
        outside = torch.mps.get_rng_state()
        g.set_rng_state(seed)
        seed.zero_()
        self.assertTrue(torch.equal(ga, g.replay(x, state)))
        self.assertTrue(torch.equal(outside, torch.mps.get_rng_state()))
        for invalid in (x, None, seed[:2], seed.int()):
            with self.assertRaises(Unsupported):
                g.set_rng_state(invalid)
        with replay_transaction():
            for action in (
                g.reset,
                lambda: g.manual_seed(1),
                lambda: g.set_rng_state(seed),
            ):
                with self.assertRaises(Unsupported):
                    action()
            with self.assertRaises(Unsupported):
                with replay_transaction():
                    pass

    @torch.inference_mode()
    def test_only_explicit_inplace_writes(self):
        class Other(Cache):
            def __init__(self, replace):
                super().__init__()
                self.register_buffer("shadow", torch.zeros_like(self.slots))
                self.replace = replace

            def forward(self, x):
                if self.replace:
                    self.slots = self.slots + x
                else:
                    self.slots.add_(x)
                    self.shadow.copy_(x)
                return self.slots

        for flag in (True, False):
            net = Other(flag).eval()
            x = torch.ones_like(net.slots)
            original = net.slots
            with self.assertRaises(Unsupported):
                capture_dynamic(
                    net, (x,), ({},), mutable_buffers=("slots",), state_mode="journal"
                )
            self.assertIs(net.slots, original)
            self.assertFalse(original.count_nonzero())
            self.assertFalse(net.shadow.count_nonzero())
