"""Storage boundaries and rollback for strided state replay."""

import unittest
import torch
from benchmarks.field.strided_state import check
from metalport.graph import capture_dynamic
from metalport.graph_state import _layout_extent, _state_view
from metalport.runtime import Unsupported


class Layout(unittest.TestCase):
    def test_layout_checks(self):
        self.assertEqual(_layout_extent((2, 4), (1, 3), 5), 16)
        self.assertEqual(_layout_extent((1, 3), (0, 1), 0), 3)
        for size, stride, base in [
            ((2, 4), (1, 1), 0),
            ((4,), (0,), 0),
            ((4,), (-1,), 3),
            ((4,), (1,), -1),
            ((4,), (1,), 2**31 - 2),
            ((1,), (1, 1), 0),
            ((0,), (1,), 0),
        ]:
            with (
                self.subTest(size=size, stride=stride, base=base),
                self.assertRaises(Unsupported),
            ):
                _layout_extent(size, stride, base)

    def test_logical_extent_is_not_allocation_size(self):
        buf = torch.arange(64)
        self.assertTrue(torch.equal(_state_view(buf[:8], (4,), (2,), 1), buf[1:8:2]))
        with self.assertRaises(Unsupported):
            _state_view(buf[:8], (5,), (2,), 1)
        with self.assertRaises(Unsupported):
            _state_view(buf[1:], (1,), (1,), 0)


@unittest.skipUnless(torch.backends.mps.is_available(), "needs Metal")
class Replays(unittest.TestCase):
    def test_interleaved(self):
        for layout in ("channel", "time", "head", "plane"):
            with self.subTest(layout=layout):
                check(layout, torch.float32, 203384, 4, capacity=15, width=8, pad=1)

    @torch.inference_mode()
    def test_dynamic_overrun_rolls_back_and_reuses_graph(self):
        class Write(torch.nn.Module):
            def forward(self, state, x):
                state.add_(1)
                state.as_strided((x.size(0), 3), (6, 2), 1).copy_(x)
                return state

        size = torch.export.Dim("tokens", min=1, max=96)

        def values(n):
            return torch.zeros(n, 3, device="mps")

        storage = torch.arange(96, device="mps", dtype=torch.float32)
        original = storage.clone()
        # A large buffer backs a smaller argument. The later update must
        # not see or mutate the storage beyond that argument.
        graph = capture_dynamic(
            Write().eval(),
            (storage[:48], values(3)),
            ({0: size}, {0: torch.export.Dim("updates", min=1, max=8)}),
            mutable_inputs=(0,),
            state_mode="journal",
        )
        with self.assertRaises(Unsupported):
            graph.replay(storage[:4], values(3))
        self.assertTrue(torch.equal(original, storage))
        result = graph.replay(storage[:48], values(8))
        self.assertTrue(torch.equal(result, storage[:48]))
        self.assertTrue(torch.equal(storage[48:], original[48:]))
        self.assertTrue(torch.equal(storage[1:48:2], torch.zeros_like(storage[1:48:2])))

    @torch.inference_mode()
    def test_overlapping_destination_rejected_before_execution(self):
        class Overlap(torch.nn.Module):
            def forward(self, state, x):
                state.as_strided((3, 3), (1, 1)).add_(x[0])
                return state, x

        args = (torch.ones(17, device="mps"), torch.ones(3, device="mps"))
        with self.assertRaises(Unsupported):
            capture_dynamic(
                Overlap().eval(),
                args,
                ({}, {0: torch.export.Dim("n", min=1, max=7)}),
                mutable_inputs=(0,),
                state_mode="journal",
            )
        self.assertTrue(torch.all(args[0] == 1))
