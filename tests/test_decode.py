"""Replay must not reuse index guards after writes to the indices."""

import unittest

import torch
from torch.export import Dim

from metalport.graph import capture_dynamic
from metalport.runtime import Unsupported, session


class Update(torch.nn.Module):
    def __init__(self, mode):
        super().__init__()
        self.mode = mode

    def forward(self, ids, values, banks):
        offset = ids[:1].clone()
        for n in range(3):
            index = ids
            if self.mode in ("derived", "modified", "alias", "next"):
                if self.mode != "next":
                    offset = ids[:1].clone()
                if n == 2 and self.mode == "modified":
                    offset.add_(10)
                if n == 2 and self.mode == "alias":
                    offset.view(-1).add_(10)
                index = torch.arange(ids.size(0), device=ids.device) + offset
                offset.add_(5)
            if self.mode == "input" and n == 2:
                ids.add_(10)
            bank = banks[n]
            if self.mode == "smaller" and n == 2:
                bank = bank[:3]
            if self.mode == "larger" and n == 0:
                bank = bank[:6]
            bank.index_copy_(0, index, values)
        return banks.sum(dim=0)


@unittest.skipUnless(torch.backends.mps.is_available(), "requires MPS")
class GuardTests(unittest.TestCase):
    @torch.inference_mode()
    def test_reuse(self):
        for mode in (
            "direct",
            "larger",
            "derived",
            "modified",
            "alias",
            "next",
            "input",
            "smaller",
        ):
            with self.subTest(mode=mode):
                net = Update(mode).eval()
                positions = torch.arange(3, device="mps")
                values = torch.randn(3, 5, device="mps")
                banks = torch.zeros(3, 8, 5, device="mps")
                d = Dim("length", min=2, max=6)
                args = (positions, values, banks)
                graph = capture_dynamic(
                    net,
                    args,
                    ({0: d}, {0: d}, {}),
                    mutable_inputs=(0, 2) if mode == "input" else (2,),
                )
                if mode in ("direct", "larger", "derived"):
                    self.assertEqual(graph.checked_indices, 1)
                    with session("mps") as counts:
                        for offset in (0, 3, 2):
                            expected = banks.clone()
                            actual = graph.replay(positions + offset, values, banks)
                            torch.testing.assert_close(
                                actual, net(positions + offset, values, expected)
                            )
                            self.assertTrue(torch.equal(expected, banks))
                        self.assertEqual(counts["graph/dynamic_index_check"], 3)
                    offset = 7
                else:
                    self.assertGreaterEqual(graph.checked_indices, 2)
                    offset = 1
                before = banks.clone()
                ids = positions + offset
                with self.assertRaisesRegex(Unsupported, "index"):
                    graph.replay(ids, values, banks)
                self.assertTrue(torch.equal(before, banks))
                self.assertTrue(torch.equal(ids, positions + offset))

    @torch.inference_mode()
    def test_native_dynamic_sdpa(self):
        class Scores(torch.nn.Module):
            def forward(self, q, k, v, mask):
                return torch.nn.functional.scaled_dot_product_attention(
                    q, k, v, mask, scale=0.125
                )

        net = Scores().eval()
        dim = Dim("length", min=1, max=128)

        def inputs(n):
            def data(m):
                return torch.randn(2, 4, m, 64, device="mps")

            return (
                data(n),
                data(128),
                data(128),
                torch.randn(2, 1, n, 128, device="mps"),
            )

        graph = capture_dynamic(net, inputs(4), ({2: dim}, {}, {}, {2: dim}))
        self.assertEqual(graph.fusions, 0)
        self.assertIn(
            torch.ops.aten.scaled_dot_product_attention.default,
            [n.target for n in graph.program.graph.nodes],
        )
        for size in (1, 9, 10, 128):
            a = inputs(size)
            self.assertTrue(torch.equal(graph.replay(*a), net(*a)))

    @torch.inference_mode()
    def test_stateful_sdpa(self):
        class Net(torch.nn.Module):
            def forward(self, queries, kv):
                kv.add_(0.25)
                return torch.nn.functional.scaled_dot_product_attention(queries, kv, kv)

        net = Net().eval()

        def sample(length):
            return torch.randn(2, 4, length, 16, device="mps")

        dim = Dim("queries", min=1, max=50)
        for fused in (False, True):
            g = capture_dynamic(
                net,
                (sample(5), sample(32)),
                ({2: dim}, {}),
                mutable_inputs=(1,),
                fuse_attention=fused,
            )
            self.assertEqual(g.fusions, int(fused))
            kv = sample(32)
            ref = kv.clone()
            for n in (1, 8, 10, 50):
                q = sample(n)
                torch.testing.assert_close(
                    g.replay(q, kv), net(q, ref), atol=4e-6, rtol=2e-5
                )
                self.assertTrue(torch.equal(kv, ref))


@unittest.skipUnless(torch.backends.mps.is_available(), "requires MPS")
class EpilogueTests(unittest.TestCase):
    @torch.inference_mode()
    def test_native_reductions(self):
        class Scores(torch.nn.Module):
            def __init__(self, masked):
                super().__init__()
                self.masked = masked

            def forward(self, x, bias, keep, fill, v):
                if self.masked is None:
                    logits = x + bias
                elif self.masked:
                    logits = torch.where(keep, x, fill) + bias
                else:
                    logits = x * 0.7071067811865476 + bias
                p = logits.softmax(-1, dtype=torch.float32)
                return p.to(v.dtype) @ v, p

        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            for masked in (
                (True, False) if dtype == torch.float32 else (True, False, None)
            ):
                with self.subTest(dtype=dtype, masked=masked):

                    def inputs(n):
                        def data(*shape):
                            return torch.randn(shape, device="mps", dtype=dtype)

                        return (
                            data(3, 2, n, 65),
                            data(3, 1, n, 65),
                            data(1, 1, n, 65) > -1,
                            torch.full(
                                (), torch.finfo(dtype).min, dtype=dtype, device="mps"
                            ),
                            data(3, 2, 65, 16),
                        )

                    d = Dim("length", min=1, max=32)
                    net = Scores(masked).eval()
                    g = capture_dynamic(
                        net,
                        inputs(5),
                        ({2: d},) * 3 + ({}, {}),
                        fuse_attention="scores",
                    )
                    self.assertEqual(g.fusions, 1)
                    self.assertIn(
                        torch.ops.aten.softmax.int,
                        [n.target for n in g.program.graph.nodes],
                    )
                    with session("mps") as counts:
                        for n in (1, 7, 32):
                            a = inputs(n)
                            for x, y in zip(net(*a), g.replay(*a), strict=True):
                                self.assertTrue(torch.equal(x, y))
                    self.assertEqual(counts["compiler/score_epilogue"], 3)

    @torch.inference_mode()
    def test_no_motion_across_mutation(self):
        class Net(torch.nn.Module):
            def forward(self, x, y):
                value = x * 0.5
                x.add_(y)
                return (value + x).softmax(-1)

        net = Net().eval()
        args = tuple(torch.rand(3, 8, device="mps") for _ in range(2))
        dim = Dim("rows", min=1, max=8)
        for mode in ("scores", "other", 1, None):
            with self.assertRaises(Unsupported):
                capture_dynamic(
                    net, args, ({0: dim},) * 2, mutable_inputs=(0,), fuse_attention=mode
                )


@unittest.skipUnless(torch.backends.mps.is_available(), "requires MPS")
class CommitTests(unittest.TestCase):
    @torch.inference_mode()
    def test_partial_commit(self):
        class Layers(torch.nn.Module):
            def __init__(self, mode):
                super().__init__()
                self.mode = mode

            def forward(self, idx, patch, state):
                for i in range(2):
                    bank = state[i, 0]
                    positions = idx
                    if self.mode == "range":
                        counter = idx[:1].clone()
                        positions = (
                            torch.arange(idx.size(0), device=idx.device) + counter
                        )
                        counter.add_(idx.size(0))
                    if self.mode == "two" and i == 1:
                        positions = idx + 10
                    if self.mode == "transpose":
                        bank.transpose(1, 2).index_copy_(
                            2, positions, patch.transpose(1, 2)
                        )
                    else:
                        bank.index_copy_(-2, positions, patch)
                if self.mode == "mixed":
                    state[0, 1].add_(1)
                return state[1, 0]

        dims = Dim("updates", min=1, max=80)
        for mode in ("direct", "range", "mixed", "two", "transpose"):
            with self.subTest(mode=mode):
                state = torch.zeros(2, 2, 8, 2048, 64, device="mps")
                ref = state.clone()
                net = Layers(mode).eval()

                def sample(idx):
                    return (
                        torch.tensor(idx, device="mps"),
                        torch.randn(8, len(idx), 64, device="mps"),
                    )

                g = capture_dynamic(
                    net,
                    (*sample([2, 3, 4]), state),
                    ({0: dims}, {1: dims}, {}),
                    mutable_inputs=(2,),
                )
                with session("mps") as counts:
                    for ids in ([37], [7, 2, 10], list(range(66)), [1, 888]):
                        a = sample(ids)
                        actual = g.replay(*a, state)
                        expected = net(*a, ref)
                        self.assertTrue(torch.equal(actual, expected))
                        self.assertTrue(torch.equal(state, ref))
                    self.assertEqual(
                        counts["graph/partial_commit"],
                        {"direct": 2, "range": 3, "transpose": 2}.get(mode, 0),
                    )
                    self.assertEqual(
                        counts["graph/slice_update"],
                        {"direct": 2, "range": 6}.get(mode, 0)
                        if torch.__version__.startswith("2.9.")
                        else 0,
                    )
                    with self.assertRaises(Unsupported):
                        g.replay(*sample([2048]), state)
                    self.assertTrue(torch.equal(state, ref))
                    self.assertEqual(g.replays, 4)
                    a = sample([413])
                    g.replay(*a, state)
                    net(*a, ref)
                    self.assertTrue(torch.equal(state, ref))


@unittest.skipUnless(torch.backends.mps.is_available(), "requires MPS")
class AdvancedCache(unittest.TestCase):
    @torch.inference_mode()
    def test_index_put(self):
        class Update(torch.nn.Module):
            def forward(self, bank, rows, positions, src, read):
                bank[rows, :, positions, :] = src
                return bank[read, :, positions, :]

        net = Update().eval()
        bank = torch.zeros(5, 3, 17, 4, device="mps")
        ref = bank.clone()

        def sample(n):
            return [
                torch.arange(n, device="mps") % 5,
                torch.arange(n, device="mps") - n,
                torch.randn(n, 3, 4, device="mps"),
                torch.arange(n, device="mps") % 5 - 5,
            ]

        d = Dim("patch", min=1, max=15)
        axes = ({}, *({0: d},) * 4)
        args = (bank, *sample(3))
        with self.assertRaises(Unsupported):
            capture_dynamic(net, args, axes)
        for mode in ("staged", "journal"):
            g = capture_dynamic(net, args, axes, mutable_inputs=(0,), state_mode=mode)
            for n in (1, 7, 14, 2):
                good = sample(n)
                before = bank.clone()
                for i, offset in ((0, 5), (1, -18), (1, 17), (3, -6), (3, 5)):
                    bad = sample(n)
                    bad[i][-1] = offset
                    with self.assertRaisesRegex(Unsupported, "index"):
                        g.replay(bank, *bad)
                    self.assertTrue(torch.equal(bank, before))
                expected = net(ref, *good)
                got = g.replay(bank, *good)
                self.assertTrue(torch.equal(expected, got))
                self.assertTrue(torch.equal(ref, bank))
            self.assertEqual(g.replays, 4)


@unittest.skipUnless(torch.backends.mps.is_available(), "requires MPS")
class JournalTests(unittest.TestCase):
    @torch.inference_mode()
    def test_multiple_state_rollback(self):
        class Writes(torch.nn.Module):
            def forward(self, x, y, ids, patch, lookup):
                x[0].index_copy_(1, ids, patch)
                y[1].index_copy_(1, ids, patch + 1)
                x[1].index_copy_(1, ids, patch * 2)
                return x[1], y.index_select(2, lookup)

        def inputs(ids):
            return torch.tensor(ids, device="mps"), torch.randn(
                4, len(ids), 7, device="mps"
            )

        x, y = [torch.randn(2, 4, 128, 7, device="mps") for _ in range(2)]
        a, b = x.clone(), y.clone()
        net = Writes().eval()
        d = Dim("patch", min=1, max=96)
        axes = ({}, {}, {0: d}, {1: d}, {})
        good = torch.tensor([1, 6], device="mps")
        example = (x, y, *inputs([0, 1, 2]), good)
        g = capture_dynamic(
            net, example, axes, mutable_inputs=(0, 1), state_mode="journal"
        )
        with session("mps") as counts:
            for ids in ([1], [2, 0, 5], list(range(90)), [127, 2]):
                patch = inputs(ids)
                with self.assertRaisesRegex(Unsupported, "index"):
                    g.replay(x, y, *patch, good + 128)
                self.assertTrue(torch.equal(x, a) and torch.equal(y, b))
                want = net(a, b, *patch, good)
                got = g.replay(x, y, *patch, good)
                self.assertTrue(torch.equal(x, a) and torch.equal(y, b))
                self.assertTrue(
                    torch.equal(got[0], want[0]) and torch.equal(got[1], want[1])
                )
                self.assertNotEqual(
                    got[0].untyped_storage().data_ptr(), x.untyped_storage().data_ptr()
                )
            self.assertEqual(counts["graph/journal_snapshot"], 16)
            self.assertEqual(counts["graph/journal_span"], 16)
            self.assertEqual(counts["graph/journal_restore"], 4)
            self.assertEqual(g.replays, 4)
            with self.assertRaisesRegex(Unsupported, "disjoint"):
                g.replay(x, x.view_as(x), *inputs([1]), good)
            with self.assertRaisesRegex(Unsupported, "index"):
                g.replay(x, y, *inputs([128]), good)
            self.assertTrue(torch.equal(x, a) and torch.equal(y, b))
            self.assertEqual(counts["graph/journal_snapshot"], 16)

    @torch.inference_mode()
    def test_unsupported_journal(self):
        d = Dim("patch", min=2, max=7)
        bank = torch.zeros(3, 8, 5, device="mps")
        args = (torch.arange(3, device="mps"), torch.randn(3, 5, device="mps"), bank)
        for mode in ("modified", "next", "alias"):
            graph = capture_dynamic(
                Update(mode).eval(),
                args,
                ({0: d}, {0: d}, {}),
                mutable_inputs=(2,),
                state_mode="journal",
            )
            with self.assertRaisesRegex(Unsupported, "index"):
                graph.replay(*args)
            self.assertEqual(bank.count_nonzero(), 0)
        with self.assertRaises(Unsupported):
            capture_dynamic(
                Update("smaller").eval(),
                args,
                ({0: d}, {0: d}, {}),
                mutable_inputs=(2,),
                state_mode="journal",
            )
        with self.assertRaises(Unsupported):
            capture_dynamic(
                Update("direct").eval(),
                args,
                ({0: d}, {0: d}, {}),
                mutable_inputs=(2,),
                state_mode="unchecked",
            )
        self.assertEqual(bank.count_nonzero(), 0)

    @torch.inference_mode()
    def test_overlapping_sites(self):
        class Net(torch.nn.Module):
            def forward(self, bank, first, second, third, patch, read):
                bank.index_copy_(1, first, patch)
                bank.scatter_(1, second, patch + 1)
                bank.index_copy_(1, third, patch + 2)
                return bank.index_select(1, read)

        net = Net().eval()

        def idx(ids):
            return torch.tensor(ids, device="mps")

        state = torch.randn(2, 16, 4, device="mps")
        before = state.clone()

        def sample(n):
            patch = torch.randn(2, n, 4, device="mps")
            start = idx(list(range(4, 4 + n)))
            # One batch starts before the first update, one after.
            second = (
                torch.stack([start - 1, start + 1])[:, :, None]
                .expand_as(patch)
                .contiguous()
            )
            return start, second, start.flip(0), patch

        d = Dim("length", min=1, max=8)
        good = idx([3, 4])
        g = capture_dynamic(
            net,
            (state, *sample(3), good),
            ({}, {0: d}, {1: d}, {0: d}, {1: d}, {}),
            mutable_inputs=(0,),
            state_mode="journal",
        )
        for n in (1, 4, 8):
            args = sample(n)
            with session("mps") as stats:
                with self.assertRaisesRegex(Unsupported, "index"):
                    g.replay(state, *args, good + 30)
                self.assertEqual(stats["graph/journal_snapshot"], 3)
                self.assertTrue(torch.equal(before, state))
                args[1][1, 0, 0] = 16
                with self.assertRaisesRegex(Unsupported, "index"):
                    g.replay(state, *args, good)
                self.assertTrue(torch.equal(before, state))
            args = sample(n)
            self.assertTrue(
                torch.equal(g.replay(state, *args, good), net(before, *args, good))
            )
            self.assertTrue(torch.equal(before, state))

    @torch.inference_mode()
    def test_scratch_mask_and_counter_alias(self):
        class Net(torch.nn.Module):
            def __init__(self, mode):
                super().__init__()
                self.mode = mode

            def forward(self, ids, values, state):
                mask = torch.ones_like(values).triu(1)
                mask.mul_(2)
                tmp = values.clone()
                tmp.copy_(mask + values)
                for n in range(3):
                    original = ids[:1].clone()
                    counter = original.to(device=values.device, dtype=torch.int64)
                    if n == 2:
                        if self.mode == "source":
                            original.add_(9)
                        if self.mode == "result":
                            counter.add_(9)
                    slots = torch.arange(values.size(0), device=values.device) + counter
                    state[n].index_copy_(0, slots, tmp)
                    counter.add_(1)
                return state.sum(0)

        d = Dim("rows", min=1, max=7)
        args = torch.arange(3, device="mps"), torch.randn(3, 4, device="mps")
        state = torch.randn(3, 8, 4, device="mps")
        before = state.clone()
        for mode in ("source", "result", "stable"):
            net = Net(mode).eval()
            graph = capture_dynamic(
                net,
                (*args, state),
                ({0: d}, {0: d}, {}),
                mutable_inputs=(2,),
                state_mode="journal",
            )
            if mode == "stable":
                self.assertEqual(graph.checked_indices, 1)
                self.assertTrue(
                    torch.equal(graph.replay(*args, state), net(*args, before))
                )
            else:
                with self.assertRaisesRegex(Unsupported, "index"):
                    graph.replay(*args, state)
            self.assertTrue(torch.equal(before, state))

    @torch.inference_mode()
    def test_view_coordinates(self):
        class Net(torch.nn.Module):
            def forward(self, cache, idx, patch, rows, batch_patch, read):
                cache[:, 1:].transpose(2, -1).index_copy_(
                    -1, idx, patch[:, 1:].transpose(2, -1)
                )
                cache.permute(0, 2, 1, 3)[rows, idx] = batch_patch
                return cache.index_select(2, read)

        def sample(n):
            ids = torch.arange(n, device="mps")
            return (
                ids + 2,
                torch.randn(3, 4, n, 7, device="mps"),
                ids % 3,
                torch.randn(n, 4, 7, device="mps"),
            )

        ref = torch.randn(3, 4, 35, 7, device="mps")
        cache = ref.clone()
        net = Net().eval()
        read = torch.tensor([0, 3, 17], device="mps")
        d = Dim("length", min=1, max=31)
        graph = capture_dynamic(
            net,
            (cache, *sample(3), read),
            ({}, {0: d}, {2: d}, {0: d}, {0: d}, {}),
            mutable_inputs=(0,),
            state_mode="journal",
        )
        with session("mps") as stats:
            for n in (3, 1, 31, 7):
                patch = sample(n)
                with self.assertRaisesRegex(Unsupported, "index"):
                    graph.replay(cache, *patch, read + 35)
                self.assertTrue(torch.equal(cache, ref))
                # The two operations overlap on the same cache rows.
                self.assertTrue(
                    torch.equal(
                        graph.replay(cache, *patch, read), net(ref, *patch, read)
                    )
                )
                self.assertTrue(torch.equal(cache, ref))
            self.assertEqual(stats["graph/journal_restore"], 4)
            self.assertEqual(stats["graph/journal_snapshot"], 8)
