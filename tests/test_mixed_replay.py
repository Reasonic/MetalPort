"""Variable-length, masked decoder replay with per-row cache positions."""

import importlib.util
from unittest import TestCase, skipUnless
from unittest.mock import patch

import torch

from metalport.graph import capture_decoder, replay_transaction
from metalport.runtime import Unsupported
import test_bf16_replay as models


@skipUnless(
    torch.backends.mps.is_available() and importlib.util.find_spec("transformers"),
    "requires Transformers and MPS",
)
class MixedTests(TestCase):
    def check(self, net, batch, rows, output):
        self.assertEqual(batch.lengths, tuple(r.shape[1] for r in rows))
        for i, ids in enumerate(rows):
            expected = net(input_ids=ids.contiguous(), use_cache=False).logits[:, -1]
            self.assertTrue(torch.isfinite(expected).all())
            self.assertTrue(torch.equal(expected, output[i : i + 1]))

    @torch.inference_mode()
    def test_padding_and_pauses(self):
        for dtype in (torch.float32, torch.bfloat16):
            with self.subTest(dtype=dtype):
                net = models.BatchedReplay.model().to(dtype)
                g = capture_decoder(net, 24, max_batch=3, mixed_lengths=True)
                self.assertEqual(g.lengths, ())
                ids = torch.arange(30, device="mps").reshape(3, 10) + 7
                mask = torch.tensor(
                    [[1] + [0] * 9, [0] * 4 + [1] * 6, [1] * 10],
                    device="mps",
                    dtype=torch.int32,
                )
                rows = [ids[:1, :1], ids[1:2, 4:], ids[2:]]
                with patch.object(net, "forward", side_effect=AssertionError):
                    result = g.prefill(ids.masked_fill(mask == 0, -20), mask)
                self.check(net, g, rows, result)
                count = 0
                for j in range(20):
                    flags = [True, j < 18, j % 2 == 0]
                    token = result.argmax(-1, keepdim=True)
                    for i, on in enumerate(flags):
                        if on:
                            rows[i] = torch.cat((rows[i], token[i : i + 1]), dim=1)
                            count += 1
                        else:
                            token[i] = -5
                    result.zero_()
                    with patch.object(net, "forward", side_effect=AssertionError):
                        result = g.step(token, active_mask=torch.tensor(flags))
                    token.zero_()
                    self.check(net, g, rows, result)
                self.assertEqual(count, g.incremental + g.refreshes)
                self.assertGreater(g.incremental, 0)
                self.assertGreater(g.refreshes, 0)
                with self.assertRaises(Unsupported):
                    g.step(token)
                self.assertTrue(
                    torch.equal(g.step(token, torch.zeros(3, dtype=torch.bool)), result)
                )
                self.check(net, g, [ids[:1]], g.prefill(ids[:1]))

    @torch.inference_mode()
    def test_late_failure(self):
        net = models.BatchedReplay.model()
        g = capture_decoder(net, 24, max_batch=3, mixed_lengths=True)
        ids = torch.arange(12, device="mps").reshape(2, 6)
        g.prefill(ids)
        plans = g._plan._prefill, g._plan._decode
        initial = tuple(p.replays for p in plans)
        saved = [(r.bank.clone(), r.bank.data_ptr(), r.ids.clone()) for r in g._rows]
        for fail in (
            lambda: g.step(torch.tensor([[3], [-1]], device="mps")),
            lambda: g.prefill(torch.tensor([[9, 8], [3, 2], [301, 1]], device="mps")),
        ):
            with self.assertRaises(Unsupported):
                fail()
            self.assertEqual(g.lengths, (6, 6))
            self.assertEqual(tuple(p.replays for p in plans), initial)
            self.assertEqual((g.incremental, g.refreshes), (0, 0))
            for row, (bank, ptr, history) in zip(g._rows, saved):
                self.assertEqual(ptr, row.bank.data_ptr())
                self.assertTrue(torch.equal(bank, row.bank))
                self.assertTrue(torch.equal(history, row.ids))
        result = g.step(ids[:, :1])
        rows = [torch.cat((x, x[:, :1]), 1) for x in ids.split(1)]
        self.check(net, g, rows, result)

    @torch.inference_mode()
    def test_guards(self):
        net = models.BatchedReplay.model()
        g = capture_decoder(net, 6, max_batch=2, mixed_lengths=True)
        ids = torch.tensor([[9, 1, 2, 3, 9, 9, 9]], device="mps")
        with self.assertRaises(Unsupported):
            g.step(ids[:, :1])
        for mask in (
            torch.ones_like(ids),
            torch.zeros_like(ids),
            ids.float(),
            ids,
            torch.tensor([[1, 0, 1, 0, 0, 0, 0]]),
            torch.tensor([1, 1]),
        ):
            with self.assertRaises(Unsupported):
                g.prefill(ids, mask)
        self.assertEqual(g.lengths, ())
        self.check(
            net, g, [ids[:, 1:4]], g.prefill(ids, torch.tensor([[0, 1, 1, 1, 0, 0, 0]]))
        )
        with self.assertRaises(Unsupported):
            with replay_transaction():
                g.step(ids[:, :1])
        for token, mask in (
            (ids[:, :2], None),
            (ids[:, :1], torch.tensor([2])),
            (ids[:, :1], torch.tensor([[1]])),
        ):
            with self.assertRaises(Unsupported):
                g.step(token, mask)
        self.assertEqual(g.lengths, (3,))

    @torch.inference_mode()
    def test_reorder_fork_and_replace(self):
        net = models.BatchedReplay.model()
        g = capture_decoder(net, 24, max_batch=4, mixed_lengths=True)
        x = torch.arange(12, device="mps").reshape(2, 6)
        g.prefill(x, torch.tensor([[1, 1, 0, 0, 0, 0], [1, 1, 1, 1, 1, 1]]))
        order = torch.tensor([1, 0, 1, 0], device="mps")
        out = g.select_rows(order)
        rows = [x[1:], x[:1, :2], x[1:], x[:1, :2]]
        self.check(net, g, rows, out)
        self.assertEqual(len({r.bank.data_ptr() for r in g._rows}), 4)
        token = torch.arange(40, 44, device="mps").view(4, 1)
        rows = [torch.cat((r, t), dim=1) for r, t in zip(rows, token.split(1))]
        self.check(net, g, rows, g.step(token))
        for invalid in ((), [False], [-1], [4], (1, 1, 1, 1, 1)):
            with self.assertRaises(Unsupported):
                g.select_rows(invalid)
        with self.assertRaises(Unsupported):
            g.prefill(x, replace_rows=(0, 0))
        rows[3], rows[2] = x[:1], x[1:]
        self.check(net, g, rows, g.prefill(x, replace_rows=(3, 2)))
        self.check(net, g, [rows[1]], g.select_rows([1]))
        self.check(net, g, [x[:1], x[1:]], g.prefill(x))

    @torch.inference_mode()
    def test_schedule_compaction_and_group_rollback(self):
        from metalport.queue_bridge import _REVISION

        net = models.BatchedReplay.model()
        supported = torch.version.git_version == _REVISION
        if not supported:
            with self.assertRaises(Unsupported):
                capture_decoder(net, 32, max_batch=4, mixed_lengths=True, grouped=True)
        g = capture_decoder(net, 32, max_batch=4, mixed_lengths=True, grouped=supported)
        ids = torch.tensor([[1, -1, 2, 3], [-1, 5, 6, -1], [7, 8, -1, 9]], device="mps")
        mask = ids != -1
        pos = mask.long().cumsum(-1) - 1
        saved = ids.clone()
        out = g.prefill_compact(ids, mask, pos)
        rows = [x[m][None] for x, m in zip(ids, mask)]
        self.check(net, g, rows, out)
        self.assertTrue(torch.equal(saved, ids))
        self.assertEqual(g.ready_groups(), ((0, 2), (1,)))
        self.assertEqual(g.ready_groups(torch.tensor([0, 0, 0])), ())
        with self.assertRaises(Unsupported):
            g.prefill_compact(ids, mask, pos + 1)
        g.select_rows((2, 1, 2, 0))
        rows = [rows[i] for i in (2, 1, 2, 0)]
        self.assertEqual(g.ready_groups(), ((0, 2, 3), (1,)))
        state = [s.bank.clone() for s in g._rows]
        with self.assertRaises(Unsupported):
            g.step(torch.tensor([[1], [-1], [3], [4]], device="mps"))
        self.assertEqual(g.group_calls, 0)
        for r, b in zip(g._rows, state):
            self.assertTrue(torch.equal(b, r.bank))
        tokens = torch.tensor([[4], [-30], [1], [7]], device="mps")
        out = g.step(tokens, torch.tensor([1, 0, 1, 1]))
        for i in (0, 2, 3):
            rows[i] = torch.cat((rows[i], tokens[i : i + 1]), 1)
        self.check(net, g, rows, out)
        self.assertEqual(g.group_calls, int(supported))

    @torch.inference_mode()
    def test_paired_unpadded_graph(self):
        net = models.BatchedReplay.model()
        g = capture_decoder(net, 32, max_batch=2, mixed_lengths=True)
        g.capture_pairs()
        ids = torch.tensor([[-1, 2, 3, -1], [7, -1, 8, 9]], device="mps")
        mask = ids != -1
        rows = [x[m][None] for x, m in zip(ids, mask)]
        self.check(
            net, g, rows, g.prefill_compact(ids, mask, mask.long().cumsum(-1) - 1)
        )
        for i in range(4):
            x = torch.tensor([[i + 1], [i + 3]], device="mps")
            old = g._pair.replays
            rows = [torch.cat((r, v), 1) for r, v in zip(rows, x.split(1))]
            self.check(net, g, rows, g.step(x))
            self.assertEqual(g._pair.replays, old + 1)
            for row in g._rows:
                self.assertFalse(row.bank[..., row.ids.size(1) :, :].count_nonzero())
        old = [r.bank.clone() for r in g._rows]
        g.step(ids[:, :1], torch.zeros(2, dtype=torch.bool))
        with self.assertRaises(Unsupported):
            g.step(torch.tensor([[1], [-1]], device="mps"))
        for a, r in zip(old, g._rows):
            self.assertTrue(torch.equal(a, r.bank))

    @torch.inference_mode()
    def test_grouping_fails_closed_on_cache_drift(self):
        from metalport.queue_bridge import _REVISION

        if torch.version.git_version != _REVISION:
            self.skipTest("requires qualified grouped replay build")
        net = models.BatchedReplay.model()
        g = capture_decoder(net, 32, max_batch=2, mixed_lengths=True, grouped=True)
        ids = torch.tensor([[1, 3, 5], [2, 4, 6]], device="mps")
        tokens = torch.tensor([[7], [8]], device="mps")
        g.prefill(ids)
        original = g._forward

        def drift(t, bank, full):
            row = original(t, bank, full)
            if t.size(0) > 1:
                row.bank[..., 0, :].fill_(101)
            return row

        with patch.object(g, "_forward", side_effect=drift):
            out = g.step(tokens)
        self.assertFalse(g.grouped)
        self.assertEqual(g.group_calls, 0)
        self.assertEqual(g.group_fallback, "score or live cache mismatch")
        self.check(net, g, torch.cat((ids, tokens), dim=1).split(1), out)
        for row in g._rows:
            self.assertFalse((row.bank[..., 0, :] == 101).all())
        guarded = capture_decoder(
            models.BatchedReplay.model("qwen"),
            32,
            max_batch=2,
            mixed_lengths=True,
            grouped=True,
        )
        self.assertFalse(guarded.grouped)
        self.assertEqual(guarded.group_fallback, "per-head normalization")
