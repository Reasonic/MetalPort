"""Check MPS RNG isolation across failed and successful dynamic replays."""

import unittest

import torch
from torch.export import Dim

from metalport.graph import capture_dynamic
from metalport.runtime import Unsupported


class Draws(torch.nn.Module):
    def forward(self, data, state, index):
        sample = torch.rand_like(data) + torch.randn_like(data)
        output = torch.nn.functional.dropout(sample, p=0.35, training=True)
        state.add_(output)
        return output, state.index_select(1, index)


@unittest.skipUnless(torch.backends.mps.is_available(), "requires MPS")
class GraphRNG(unittest.TestCase):
    @torch.inference_mode()
    def test_scratch_view_is_fresh(self):
        class Window(torch.nn.Module):
            def forward(self, data, state, index):
                tmp = data.clone()
                tmp.transpose(0, 1)[:3].copy_(data[:, 3:6].T)
                state.add_(tmp)
                return state.index_select(1, index) + 0

        model = Window().eval()
        b = Dim("batch", min=1, max=8)
        x = torch.arange(24, device="mps", dtype=torch.float32).reshape(3, 8)
        before = x.clone()
        state = torch.zeros_like(x)
        good = torch.tensor([0, 1], device="mps")
        graph = capture_dynamic(
            model,
            (x, state, good),
            ({0: b}, {0: b}, {}),
            mutable_inputs=(1,),
            state_mode="journal",
        )
        with self.assertRaises(Unsupported):
            graph.replay(x, state, good + 8)
        self.assertTrue(torch.equal(x, before))
        self.assertFalse(state.count_nonzero())
        self.assertTrue(torch.equal(graph.replay(x, state, good), x[:, 3:5]))
        self.assertTrue(torch.equal(x, before))

    @torch.inference_mode()
    def test_isolated_retry_and_reseed(self):
        model = Draws().eval()
        b = Dim("batch", min=1, max=16)
        good = torch.tensor([0, 31], device="mps")
        bad = torch.tensor([0, 32], device="mps")
        sample = torch.ones(2, 32, device="mps")
        original = torch.mps.get_rng_state()
        self.addCleanup(torch.mps.set_rng_state, original)
        for mode in ("staged", "journal"):
            graph = capture_dynamic(
                model,
                (sample, sample.clone(), good),
                ({0: b}, {0: b}, {}),
                mutable_inputs=(1,),
                state_mode=mode,
            )
            for invalid in (-1, 2**63, True, 1.5):
                with self.assertRaises(Unsupported):
                    graph.manual_seed(invalid)
            for seed in (478, 14, 478):
                torch.mps.manual_seed(seed)
                expected = torch.mps.get_rng_state()
                torch.mps.manual_seed(seed + 1)
                outside = torch.mps.get_rng_state()
                graph.manual_seed(seed)
                self.assertTrue(torch.equal(outside, torch.mps.get_rng_state()))
                for size in (1, 3, 16, 5):
                    x = torch.ones(size, 32, device="mps")
                    state = x.clone()
                    with self.assertRaises(Unsupported):
                        graph.replay(x, state, bad)
                    self.assertTrue(torch.equal(state, x))
                    self.assertTrue(torch.equal(outside, torch.mps.get_rng_state()))
                    actual = graph.replay(x, state, good)
                    self.assertTrue(torch.equal(outside, torch.mps.get_rng_state()))
                    torch.mps.set_rng_state(expected)
                    ref = x.clone()
                    result = model(x, ref, good)
                    expected = torch.mps.get_rng_state()
                    torch.mps.set_rng_state(outside)
                    for a, r in zip((*actual, state), (*result, ref)):
                        self.assertTrue(torch.equal(a, r))
            self.assertEqual(graph.replays, 12)
            graph.reset()
            with self.assertRaises(Unsupported):
                graph.manual_seed(42)
