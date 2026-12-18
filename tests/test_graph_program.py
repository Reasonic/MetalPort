"""Native graph tests without external model dependencies."""

from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch.nn import functional as F

import metalport
from metalport.compat import run_script
from metalport.compiler import use_compiler
from metalport.graph import (
    CUDAGraph,
    _REVISIONS,
    capture,
    graph,
    graph_pool_handle,
    is_current_stream_capturing,
)
from metalport.runtime import Unsupported


@unittest.skipUnless(
    torch.backends.mps.is_available() and torch.version.git_version in _REVISIONS,
    "Requires the tested MPS buffer layout",
)
class ProgramTests(unittest.TestCase):
    @torch.inference_mode()
    def test_token_cache_and_views(self):
        weight = torch.randn(25, 128, device="mps")
        ix = torch.tensor([0], device="mps")
        ids = torch.tensor([[2]], device="mps")
        k = torch.zeros(1, 2, 16, 32, device="mps")
        v = torch.zeros_like(k)
        calls = []

        def step():
            calls.append(1)
            x = F.embedding(ids, weight).view(1, 1, 4, 32).transpose(1, 2)
            a, b = x.chunk(2, dim=1)
            k.index_copy_(2, ix, a)
            v.index_copy_(2, ix, b)
            return torch.cat((a, b), dim=1) + b.mean(dim=1, keepdim=True), x

        g, (out, view) = capture(step)
        self.assertFalse(torch.count_nonzero(k))
        for i in range(16):
            ix.fill_(i)
            ids.fill_(i + 2)
            g.replay()
            x = weight[i + 2].reshape(1, 4, 1, 32)
            torch.testing.assert_close(view, x)
            torch.testing.assert_close(out, x + x[:, 2:].mean(dim=1, keepdim=True))
        self.assertEqual(calls, [1])
        for i, j in ((16, 0), (-1, 4), (7, 25), (13, -4)):
            ix.fill_(i)
            ids.fill_(j)
            before = [t.clone() for t in (out, view, k, v)]
            with self.assertRaisesRegex(Unsupported, "bounds"):
                g.replay()
            for t, saved in zip((out, view, k, v), before):
                self.assertTrue(torch.equal(t, saved))
        ix.zero_()
        ids.fill_(1)
        g.replay()
        self.assertTrue(torch.equal(view.flatten(), weight[1]))

    @torch.inference_mode()
    def test_attention_cache_counter(self):
        q = torch.randn(1, 4, 1, 32, device="mps")
        k = torch.zeros(1, 2, 8, 32, device="mps")
        v = torch.zeros_like(k)
        offset = torch.zeros((), dtype=torch.long, device="mps")
        bias = torch.zeros(1, 1, 1, 8, device="mps")

        def step():
            pos = torch.arange(1, device="mps") + offset
            offset.add_(1)
            a, b = q.chunk(2, dim=1)
            k.index_copy_(2, pos, a)
            v.index_copy_(2, pos, b)
            return F.scaled_dot_product_attention(
                q, k, v, bias, scale=0.125, enable_gqa=True
            )

        g, out = capture(step)
        for i in range(8):
            q.normal_()
            bias.fill_(-torch.inf)
            bias[..., : i + 1].zero_()
            g.replay()
            self.assertEqual(offset.item(), i + 1)
            torch.testing.assert_close(k[:, :, i : i + 1], q[:, :2])
            gold = F.scaled_dot_product_attention(
                q.cpu(),
                k.cpu().repeat_interleave(2, 1),
                v.cpu().repeat_interleave(2, 1),
                bias.cpu(),
                scale=0.125,
            )
            torch.testing.assert_close(out.cpu(), gold)
        with self.assertRaisesRegex(Unsupported, "bounds"):
            g.replay()
        self.assertEqual(offset.item(), 8)

    @torch.inference_mode()
    def test_pool_and_manual_capture(self):
        pool = graph_pool_handle()
        a, b = CUDAGraph(), CUDAGraph()
        x = torch.ones(4096, device="mps")
        state = torch.zeros_like(x)
        a.capture_begin(pool=pool)
        self.assertTrue(is_current_stream_capturing())
        state.add_(x)
        a.capture_end()
        self.assertFalse(is_current_stream_capturing())
        size = pool.scratch_bytes
        self.assertGreaterEqual(size, state.numel() * 4)
        with graph(b, pool=a.pool()):
            x.add_(state)
        self.assertEqual(pool.scratch_bytes, size)
        for _ in range(4):
            a.replay()
            b.replay()
        self.assertEqual(x[0].item(), 34)
        self.assertEqual(state[0].item(), 21)
        a.reset()
        b.replay()
        self.assertEqual(x[0].item(), 55)
        with self.assertRaises(Unsupported), graph(a, pool=object()):
            _ = x.relu()

    @torch.inference_mode()
    def test_philox(self):
        x = torch.ones(32768, device="mps")
        start = torch.mps.get_rng_state()
        g, (a, b) = capture(lambda: (torch.rand_like(x), torch.randn_like(x)))
        self.assertTrue(torch.equal(start, torch.mps.get_rng_state()))
        g.replay()
        old = a.clone()
        g.replay()
        self.assertFalse(torch.equal(a, old))
        torch.mps.set_rng_state(start)
        g.replay()
        self.assertTrue(torch.equal(a, old))
        g.manual_seed(2300)
        g.replay()
        u, v = a.clone(), b.clone()
        self.assertTrue((u >= 0).all() and (u < 1).all())
        self.assertAlmostEqual(float(u.mean()), 0.5, delta=0.02)
        self.assertAlmostEqual(float(v.std()), 1, delta=0.04)
        g.replay()
        self.assertFalse(torch.equal(a, u))
        self.assertFalse(torch.equal(b, v))
        g.manual_seed(2300)
        g.replay()
        self.assertTrue(torch.equal(a, u) and torch.equal(b, v))

    @torch.inference_mode()
    def test_rejections(self):
        x = torch.ones(8, device="mps")
        for fn in (
            lambda: x.view(2, 4).add_(x.view(2, 4)),
            lambda: x.add_(x.view(8)),
            lambda: x.view(2, 4),
            lambda: x.index_copy_(0, torch.ones(1, device="mps"), x[:1]),
        ):
            with self.assertRaises(Unsupported):
                capture(fn)
        self.assertTrue(torch.equal(x, torch.ones_like(x)))

    @unittest.skipUnless(
        torch.version.git_version.startswith("08187d9"), "Requires native stream pools"
    )
    @torch.inference_mode()
    def test_stream_handoff(self):
        with metalport.enable("mps", native_streams=True) as session:
            primary = session.default_queue()
            a, b = session.new_stream(), session.new_stream()
            x = torch.ones(1024, device="mps")
            g = CUDAGraph()
            with graph(g, stream=b):
                self.assertIs(session.current_queue(), b)
                y = x * x
            self.assertIs(session.current_queue(), primary)
            for i in range(1, 9):
                a.wait_stream(primary)
                with a.select():
                    x.fill_(i)
                    ready = a.record_event()
                b.wait_event(ready)
                with b.select():
                    g.replay()
                    z = y + x
                    done = b.record_event()
                primary.wait_event(done)
                self.assertTrue(torch.all(z == i * i + i).item())

    def test_script_pool(self):
        code = """import torch
p = torch.cuda.graph_pool_handle()
g = torch.cuda.CUDAGraph()
x = torch.ones((2, 4), device="cuda")
with torch.cuda.graph(g, pool=p):
    assert torch.cuda.is_current_stream_capturing()
    out = x.view(4, 2).transpose(0, 1) * 2
assert not torch.cuda.is_current_stream_capturing()
x.fill_(5)
g.replay()
assert out.sum().item() == 80
"""
        with (
            tempfile.TemporaryDirectory() as tmp,
            patch.dict("os.environ", {"METALPORT_MPS_GRAPH": "1"}),
        ):
            script = Path(tmp) / "pool.py"
            script.write_text(code)
            with use_compiler():
                for placement in ("source", "dynamic"):
                    result = run_script(script, [], placement=placement)
                    self.assertEqual(result["calls"]["cuda_graph/graph_pool_handle"], 1)

    @torch.inference_mode()
    def test_masked_rows_and_value_width(self):
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            q = torch.randn(2, 4, 3, 32, device="mps", dtype=dtype)
            k = torch.randn(2, 2, 7, 32, device="mps", dtype=dtype)
            v = torch.randn(2, 2, 7, 24, device="mps", dtype=dtype)
            mask = torch.ones(2, 1, 3, 7, device="mps", dtype=torch.bool)
            g, out = capture(
                F.scaled_dot_product_attention, q, k, v, mask, enable_gqa=True
            )
            for i in range(3):
                mask.fill_(True)
                mask[0, :, i] = False
                mask[1, :, :, : i + 1] = False
                g.replay()
                gold = F.scaled_dot_product_attention(
                    q.float().cpu(),
                    k.float().cpu(),
                    v.float().cpu(),
                    mask.cpu(),
                    enable_gqa=True,
                )
                tol = {
                    torch.float32: 1e-5,
                    torch.float16: 0.003,
                    torch.bfloat16: 0.025,
                }[dtype]
                torch.testing.assert_close(out.float().cpu(), gold, atol=tol, rtol=tol)
                self.assertFalse(out[0, :, i].count_nonzero())

    @torch.inference_mode()
    def test_failed_capture_cleanup(self):
        with self.assertRaises(Unsupported):
            capture(torch.sigmoid, torch.ones(4, dtype=torch.long, device="mps"))
        self.assertFalse(is_current_stream_capturing())
        x = torch.ones(4, device="mps")
        g, y = capture(torch.sigmoid, x)
        g.replay()
        torch.testing.assert_close(y, torch.sigmoid(x))

    @torch.inference_mode()
    def test_guard_before_write(self):
        x = torch.randn(2, 5, device="mps")
        mask = torch.ones(2, 5, dtype=torch.bool, device="mps")
        state = torch.zeros_like(x)

        def forward():
            if torch.all(mask == 1):
                state.copy_(x)
            return x * 2, torch.all(mask == 1)

        g, (y, flag) = capture(forward)
        g.replay()
        self.assertTrue(flag)
        self.assertTrue(torch.equal(state, x))
        before = state.clone()
        x.add_(3)
        mask[0, 2] = False
        with self.assertRaisesRegex(Unsupported, "branch changed"):
            g.replay()
        self.assertTrue(torch.equal(state, before))
        self.assertTrue(torch.equal(y, before * 2))
        mask.fill_(True)
        g.replay()
        self.assertTrue(torch.equal(state, x))

    @torch.inference_mode()
    def test_modified_index_is_not_a_checked_input(self):
        ids = torch.zeros(1, dtype=torch.long, device="mps")
        weight = torch.ones(3, 8, device="mps")

        def forward():
            ids.add_(5)
            return F.embedding(ids, weight)

        with self.assertRaisesRegex(Unsupported, "checked external"):
            capture(forward)
        self.assertFalse(ids.item())

    @torch.inference_mode()
    def test_stems_and_static_ranges(self):
        torch.manual_seed(29135)
        for dim in (1, 2):
            shape = (2, 4) + (32,) * dim
            x = torch.randn(shape, device="mps")
            w = torch.randn((6, 2) + (3,) * dim, device="mps") / (2 * 3**dim) ** 0.5
            bias = torch.randn(6, device="mps")
            conv = F.conv1d if dim == 1 else F.conv2d

            def forward():
                t = conv(x, w, bias, stride=2, groups=2, padding=1)
                z = t.flatten(2).transpose(1, 2).contiguous()
                a, b, c = z.view(2, -1, 3, 2).unbind(2)
                out = F.layer_norm(a + b * c, (2,)).tanh()
                mask = torch.arange(out.size(1), device="mps") > 8
                return out.masked_fill(mask[None, :, None], -1)

            g, out = capture(forward)
            for _ in range(3):
                x.normal_()
                g.replay()
                torch.testing.assert_close(out, forward(), atol=2e-4, rtol=2e-4)

    @torch.inference_mode()
    def test_high_offset_normalization(self):
        x = torch.tensor([[1024.0, 1024.03125], [77.0, 77.0001220703125]], device="mps")
        g, y = capture(F.layer_norm, x, (2,))
        g.replay()
        ref = F.layer_norm(x.cpu().double(), (2,))
        torch.testing.assert_close(y.cpu(), ref.float(), rtol=1.0e-5, atol=1.0e-5)

    @torch.inference_mode()
    def test_boolean_count_and_dynamic_gather(self):
        mask = torch.tensor([[1, 1, 0], [1, 0, 0]], dtype=torch.bool, device="mps")

        def forward():
            rows = torch.arange(2, device="mps")[:, None, None]
            cols = torch.arange(3, device="mps")[None, None, :]
            visible = mask[rows, cols] & (cols >= 1)
            part = mask[:, :2]
            if part.sum() == part.numel():
                return visible
            return visible, mask.sum()

        g, (out, count) = capture(forward)
        for i in (False, True):
            mask[1, 2] = i
            g.replay()
            self.assertTrue(torch.equal(out, forward()[0]))
            self.assertEqual(count.item(), int(mask.sum()))
        mask[1, 1] = True
        with self.assertRaisesRegex(Unsupported, "branch changed"):
            g.replay()

    @torch.inference_mode()
    def test_exposed_view_metadata(self):
        x = torch.ones(6, device="mps")
        g, y = capture(lambda: (x + 1).view(2, 3))
        g.replay()
        y.transpose_(0, 1)
        with self.assertRaises(Unsupported):
            g.replay()
