"""Control flow in exported MPS graphs, including branch-local index guards."""

import unittest
from unittest.mock import patch

import torch
from torch.export import Dim
from torch.nn import functional as F

from metalport.graph import capture_dynamic
from metalport.runtime import Unsupported, session


class Lookup(torch.nn.Module):
    def forward(self, lookup, table, ids, fallback):
        def read(w, i, x):
            return F.embedding(i, w) + x

        def skip(w, i, x):
            return x.relu()

        return torch.cond(lookup, read, skip, (table, ids, fallback))


class Repeat(torch.nn.Module):
    def forward(self, table, ids, limit, x):
        def cond(i, y):
            return i < limit

        def body(i, y):
            return i + 1, y + table.index_select(0, ids + i)

        return torch.while_loop(cond, body, (torch.zeros_like(limit), x))[1]


class Stateful(torch.nn.Module):
    def forward(self, state, slots, values, table, ids, flag):
        state.index_copy_(0, slots, values)
        return torch.cond(
            flag,
            lambda t, i: t[i] + 1,
            lambda t, i: t.index_select(0, i) - 1,
            (table, ids),
        )


@unittest.skipUnless(torch.backends.mps.is_available(), "requires MPS")
class ControlFlow(unittest.TestCase):
    def setUp(self):
        self.table = torch.arange(64, device="mps", dtype=torch.float32).reshape(8, 8)
        self.rows = {0: Dim("rows", min=2, max=8)}

    @torch.inference_mode()
    def test_branch_local_embedding(self):
        flag = torch.tensor(True, device="mps")
        ids = torch.arange(4, device="mps")
        model = Lookup().eval()
        graph = capture_dynamic(
            model,
            (flag, self.table, ids, self.table[:4].clone()),
            ({}, {}, self.rows, self.rows),
        )
        self.assertEqual(graph.checked_indices, 1)
        with (
            patch.object(model, "forward", side_effect=AssertionError),
            session("mps") as counts,
        ):
            for n in (3, 8, 2):
                ids = torch.arange(n, device="mps")
                x = self.table[:n].clone()
                self.assertTrue(
                    torch.equal(graph.replay(flag, self.table, ids, x), 2 * x)
                )
                ids[-1] = 8
                before = counts["graph/dynamic_index_check"]
                self.assertTrue(torch.equal(graph.replay(~flag, self.table, ids, x), x))
                self.assertEqual(counts["graph/dynamic_index_check"], before)
                with self.assertRaisesRegex(Unsupported, "out of bounds"):
                    graph.replay(flag, self.table, ids, x)
                self.assertEqual(counts["graph/dynamic_index_check"], before + 1)
        self.assertEqual(graph.replays, 6)

    @torch.inference_mode()
    def test_loop_checks_later_iterations(self):
        ids = torch.arange(4, device="mps")
        limit = torch.tensor(2, device="mps")
        x = torch.zeros_like(self.table[:4])
        graph = capture_dynamic(
            Repeat().eval(), (self.table, ids, limit, x), ({}, self.rows, {}, self.rows)
        )
        self.assertEqual(graph.checked_indices, 1)
        for n in (3, 6):
            ids = torch.arange(n, device="mps")
            x = self.table[:n].clone()
            ref = x + self.table[:n] + self.table[1 : n + 1]
            with session("mps") as counts:
                self.assertTrue(
                    torch.equal(graph.replay(self.table, ids, limit, x), ref)
                )
                self.assertEqual(counts["graph/dynamic_index_check"], 2)
                ids[-1] = 7
                with self.assertRaisesRegex(Unsupported, "out of bounds"):
                    graph.replay(self.table, ids, limit, x)
                self.assertEqual(counts["graph/dynamic_index_check"], 4)
                self.assertTrue(
                    torch.equal(graph.replay(self.table, ids + 50, limit * 0, x), x)
                )
                self.assertEqual(counts["graph/dynamic_index_check"], 4)

    @torch.inference_mode()
    def test_rollback_on_late_loop_error(self):
        class UpdateAndRead(Repeat):
            def forward(self, state, slots, table, ids, limit, x):
                state.index_copy_(0, slots, x)
                return super().forward(table, ids, limit, x)

        table = torch.arange(160 * 8, device="mps", dtype=torch.float32).view(160, 8)
        axis = {0: Dim("count", min=2, max=128)}
        for mode in ("staged", "journal"):
            state = torch.zeros_like(table)
            limit = torch.tensor(4, device="mps")
            initial = torch.arange(3, device="mps")
            graph = capture_dynamic(
                UpdateAndRead().eval(),
                (state, initial + 1, table, initial, limit, table[:3].clone()),
                ({}, axis, {}, axis, {}, axis),
                mutable_inputs=(0,),
                state_mode=mode,
            )
            self.assertEqual(graph.checked_indices, 2)
            # Both sides of the 64-index fast path, with a noncontiguous
            # row selection and a fault in the final loop iteration.
            for n in (64, 65, 128, 2):
                ids = torch.arange(n, device="mps")
                slots = (ids * 13 + 5) % 160
                x = table[:n].clone() + n
                previous = state.clone()
                ids[-1] = 157
                with self.assertRaisesRegex(Unsupported, "out of bounds"):
                    graph.replay(state, slots, table, ids, limit, x)
                self.assertTrue(torch.equal(state, previous))
                ids[-1] = 156
                out = graph.replay(state, slots, table, ids, limit, x)
                ref = x + sum(table.index_select(0, ids + i) for i in range(4))
                self.assertTrue(torch.equal(out, ref))
                previous.index_copy_(0, slots, x)
                self.assertTrue(torch.equal(state, previous))

    @torch.inference_mode()
    def test_rollback_after_conditional_read(self):
        for state_mode in ("staged", "journal"):
            state = torch.zeros_like(self.table)
            values = self.table[1:5].clone()
            ids = torch.arange(4, device="mps")
            flag = torch.tensor(True, device="mps")
            args = state, ids + 1, values, self.table, ids, flag
            graph = capture_dynamic(
                Stateful().eval(),
                args,
                ({}, self.rows, self.rows, {}, self.rows, {}),
                mutable_inputs=(0,),
                state_mode=state_mode,
            )
            self.assertEqual(graph.checked_indices, 3)
            for enabled in (True, False):
                flag.fill_(enabled)
                state.zero_()
                ids[-1] = 8
                with self.assertRaisesRegex(Unsupported, "out of bounds"):
                    graph.replay(*args)
                self.assertFalse(state.count_nonzero().item())
                ids[-1] = -1 if enabled else 7
                result = graph.replay(*args)
                self.assertTrue(
                    torch.equal(result, self.table[ids] + (1 if enabled else -1))
                )
                self.assertTrue(torch.equal(state[1:5], values))
            self.assertEqual(graph.replays, 2)

    @torch.inference_mode()
    def test_nested_sdpa_keeps_decomposed_regions(self):
        class Attention(torch.nn.Module):
            def forward(self, x, k, v, flag, second):
                def explicit(q, k, v):
                    return F.scaled_dot_product_attention(q, k, v)

                def choose(q, k, v):
                    return torch.cond(
                        second, explicit, lambda q, k, v: q.relu(), (q, k, v)
                    )

                def arithmetic(q, k, v):
                    return ((q @ k.transpose(-1, -2)) * 0.25).softmax(-1) @ v

                return torch.cond(flag, choose, arithmetic, (x, k, v))

        def values(n):
            rng = torch.Generator().manual_seed(n)
            return tuple(
                torch.randn(1, 2, m, 16, generator=rng).to("mps") for m in (n, 9, 9)
            )

        flags = torch.tensor(True, device="mps"), torch.tensor(False, device="mps")
        shapes = ({2: Dim("rows", min=3, max=8)}, {}, {}, {}, {})
        for mode, count, native in [(False, 0, 1), ("sdpa", 1, 0), (True, 2, 0)]:
            with self.subTest(mode=mode):
                graph = capture_dynamic(
                    Attention().eval(),
                    (*values(4), *flags),
                    shapes,
                    fuse_attention=mode,
                )
                self.assertEqual(graph.fusions, count)
                self.assertEqual(graph.native_sdpa_sites, native)
                for n in (3, 8):
                    q, k, v = values(n)
                    for a, b, expected in (
                        (True, True, F.scaled_dot_product_attention(q, k, v)),
                        (True, False, q.relu()),
                        (
                            False,
                            True,
                            ((q @ k.transpose(-1, -2)) * 0.25).softmax(-1) @ v,
                        ),
                    ):
                        got = graph.replay(
                            q, k, v, flags[int(not a)], flags[int(not b)].clone()
                        )
                        tol = (
                            1e-5 if mode is True or (mode == "sdpa" and a and b) else 0
                        )
                        torch.testing.assert_close(got, expected, atol=tol, rtol=tol)

    @torch.inference_mode()
    def test_sdpa_only_requires_matching_call(self):
        ids = torch.arange(4, device="mps")
        args = torch.tensor(True, device="mps"), self.table, ids, self.table[:4].clone()
        with self.assertRaisesRegex(Unsupported, "No supported attention"):
            capture_dynamic(
                Lookup().eval(),
                args,
                ({}, {}, self.rows, self.rows),
                fuse_attention="sdpa",
            )

    @torch.inference_mode()
    def test_live_vocabulary(self):
        class Embed(torch.nn.Module):
            def forward(self, table, ids):
                return F.embedding(ids, table)

        n = {0: Dim("vocab", min=3, max=16)}
        ids = torch.arange(4, device="mps")
        flag = torch.tensor(True, device="mps")
        zeros = torch.zeros_like(self.table[:4])
        direct = capture_dynamic(Embed().eval(), (self.table, ids), (n, {}))
        branch = capture_dynamic(
            Lookup().eval(), (flag, self.table[:7].clone(), ids, zeros), ({}, n, {}, {})
        )
        for graph in direct, branch:
            self.assertEqual(graph.checked_indices, 1)
        for size in (6, 16, 4):
            table = torch.randn(size, 8, device="mps")
            ids[-1] = size - 1
            ref = table[ids]
            self.assertTrue(torch.equal(direct.replay(table, ids), ref))
            self.assertTrue(torch.equal(branch.replay(flag, table, ids, zeros), ref))
            ids[-1] = size
            self.assertTrue(torch.equal(branch.replay(~flag, table, ids, zeros), zeros))
            with self.assertRaisesRegex(Unsupported, "out of bounds"):
                direct.replay(table, ids)
            with self.assertRaisesRegex(Unsupported, "out of bounds"):
                branch.replay(flag, table, ids, zeros)
