"""A symbolic length can shrink even when the source indices are unchanged."""

import unittest

import torch
from torch.export import Dim

from metalport.graph import capture_dynamic
from metalport.runtime import Unsupported, session


class TwoPrefixes(torch.nn.Module):
    def forward(self, state, a, b, idx, values):
        state[0, : a.size(0)].index_copy_(0, idx, values)
        state[1, : b.size(0)].index_copy_(0, idx, values + 1)
        return state.sum()


class TailOfPrefix(torch.nn.Module):
    def forward(self, state, a, ids, values, table):
        state[: a.size(0)][-2:].index_copy_(0, ids, values)
        return table.index_select(0, ids + 1)


class ChangingIndex(torch.nn.Module):
    def forward(self, state, a, b, idx, values):
        scratch = idx.clone()
        state[0, : a.size(0)].index_copy_(0, scratch, values)
        scratch.add_(1)
        state[1, : b.size(0)].index_copy_(0, scratch, values)
        return state.sum()


@unittest.skipUnless(torch.backends.mps.is_available(), "requires MPS")
class DynamicSpans(unittest.TestCase):
    def example(self, model, mode="journal"):
        state = torch.arange(2 * 256 * 3, dtype=torch.float32, device="mps").reshape(
            2, 256, 3
        )
        ids = torch.arange(5, device="mps")
        values = torch.full((5, 3), -1.0, device="mps")
        a = torch.zeros(21, device="mps")
        b = torch.zeros(17, device="mps")
        rows = {0: Dim("rows", min=2, max=128)}
        graph = capture_dynamic(
            model.eval(),
            (state, a, b, ids, values),
            (
                {},
                {0: Dim("a", min=3, max=180)},
                {0: Dim("b", min=3, max=180)},
                rows,
                rows,
            ),
            mutable_inputs=(0,),
            state_mode=mode,
        )
        return graph, state

    @torch.inference_mode()
    def test_dynamic_guard_rechecks_each_limit(self):
        for mode in ("journal", "staged"):
            graph, state = self.example(TwoPrefixes(), mode)
            self.assertEqual(graph.checked_indices, 2)
            for n in (2, 64, 65, 97, 4):
                idx = torch.arange(n, device="mps") + 2
                a = torch.zeros(n + 9, device="mps")
                b = torch.zeros(n + 1, device="mps")
                values = torch.full((n, 3), -n, dtype=torch.float32, device="mps")
                old = state.clone()
                with self.assertRaisesRegex(Unsupported, "out of bounds"):
                    graph.replay(state, a, b, idx, values)
                self.assertTrue(torch.equal(state, old))
                idx.sub_(1)
                with session("mps") as stats:
                    out = graph.replay(state, a, b, idx, values)
                if mode == "journal":
                    self.assertEqual(stats["graph/journal_snapshot"], 1)
                    self.assertEqual(stats["graph/index_span_reuse"], 1)
                old[0].index_copy_(0, idx, values)
                old[1].index_copy_(0, idx, values + 1)
                self.assertTrue(torch.equal(state, old))
                self.assertTrue(torch.equal(out, old.sum()))
                idx[-1] = -1
                with self.assertRaises(Unsupported):
                    graph.replay(state, a, b, idx, values)
                self.assertTrue(torch.equal(state, old))

    @torch.inference_mode()
    def test_mutated_clone_is_not_reused(self):
        graph, state = self.example(ChangingIndex())
        previous = state.clone()
        idx = torch.arange(5, device="mps")
        x = torch.zeros(5, device="mps")
        values = torch.ones(5, 3, device="mps")
        with self.assertRaisesRegex(Unsupported, "out of bounds"):
            graph.replay(state, x, x.clone(), idx, values)
        self.assertTrue(torch.equal(state, previous))
        y = torch.zeros(7, device="mps")
        graph.replay(state, x, y, idx, values)
        previous[0].index_copy_(0, idx, values)
        previous[1].index_copy_(0, idx + 1, values)
        self.assertTrue(torch.equal(state, previous))

    @torch.inference_mode()
    def test_slice_relative_to_prefix_end(self):
        state = torch.arange(40, dtype=torch.float32, device="mps").reshape(20, 2)
        old = state.clone()
        length = torch.zeros(7, device="mps")
        ids = torch.arange(2, device="mps")
        values = torch.zeros(2, 2, device="mps")
        table = torch.ones_like(values)
        graph = capture_dynamic(
            TailOfPrefix().eval(),
            (state, length, ids, values, table),
            ({}, {0: Dim("length", min=4, max=18)}, {}, {}, {}),
            mutable_inputs=(0,),
            state_mode="journal",
        )
        for n in (7, 16):
            with self.assertRaisesRegex(Unsupported, "out of bounds"):
                graph.replay(state, torch.zeros(n, device="mps"), ids, values, table)
            self.assertTrue(torch.equal(state, old))
