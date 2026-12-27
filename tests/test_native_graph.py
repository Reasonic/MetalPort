"""Compile PyTorch dispatch into an MPSGraph executable and replay it."""
import os
from pathlib import Path
import tempfile
from threading import Thread
import unittest
from unittest.mock import patch

import torch

from metalport.compat import run_script
from metalport.compiler import use_compiler
from metalport.graph import CUDAGraph, graph, _REVISIONS
from metalport.runtime import Unsupported


@unittest.skipUnless(torch.backends.mps.is_available() and torch.version.git_version in _REVISIONS,
                     "Requires the tested MPS buffer layout")
class GraphTests(unittest.TestCase):
    @torch.no_grad()
    def test_stable_state_and_inputs(self):
        for dtype in (torch.float32, torch.float16):
            g = CUDAGraph()
            x, w, state = [torch.randn(shape, device="mps", dtype=dtype)
                           for shape in ((3, 17), (17, 9), (3, 9))]
            ref = state.clone()
            with graph(g):
                h = x @ w
                combined = (h + state).relu()
                state.copy_(combined)
                out = state.sigmoid()
            self.assertTrue(torch.equal(state, ref))
            ptrs = [v.data_ptr() for v in (x, w, state, h, combined, out)]
            for _ in range(9):
                x.normal_()
                w.normal_()
                before = out._version
                g.replay()
                self.assertGreater(out._version, before)
                self.assertEqual(ptrs, [v.data_ptr() for v in (x, w, state, h, combined, out)])
                ref = (x @ w + ref).relu()
                for a, b in ((state, ref), (combined, ref), (out, ref.sigmoid()), (h, x @ w)):
                    torch.testing.assert_close(a, b)
            g.reset()
            with self.assertRaises(Unsupported):
                g.replay()

    @torch.inference_mode()
    def test_mutation_order(self):
        g = CUDAGraph()
        a = torch.full((5,), 2., device="mps")
        b = torch.ones_like(a)
        with graph(g):
            z = a - b
            a.add_(b)
            v = a * b
            b.copy_(z)
            a.sub_(b)
        for x, y, p in ((2., 1., 3.), (2., 1., 3.)):
            g.replay()
            for t, expected in ((a, x), (b, y), (v, p)):
                self.assertTrue(torch.all(t == expected).item())

    @torch.no_grad()
    def test_refusals(self):
        g = CUDAGraph()
        a = torch.randn(4, 4, device="mps")
        b = torch.randn(1, 4, device="mps")
        alias = a.detach()
        view = a.t()
        cpu = a.cpu()
        for f in (lambda: torch.rand_like(a), lambda: a + 1, lambda: a + b,
                  lambda: a + alias, lambda: view * a, lambda: cpu + cpu,
                  lambda: a.sum(), lambda: None):
            with self.assertRaises(Unsupported), graph(g):
                f()
            with self.assertRaises(Unsupported):
                g.replay()
        with graph(g):
            _ = a + a
        with self.assertRaises(Unsupported), graph(g):
            _ = a + a
        errors = []
        def replay():
            try:
                with torch.no_grad():
                    g.replay()
            except Unsupported as exc:
                errors.append(exc)
        t = Thread(target=replay)
        t.start()
        t.join()
        self.assertEqual(len(errors), 1)
        a.resize_(8, 8)
        with self.assertRaises(Unsupported):
            g.replay()

    def test_unchanged_script(self):
        source = """import torch as t
x = t.ones((8, 16), device="cuda")
state = t.zeros_like(x)
g = t.cuda.CUDAGraph()
with t.cuda.graph(g):
    state.add_(x)
    out = state * x
assert state.sum().item() == 0
for i in range(1, 7):
    x.fill_(i)
    g.replay()
    assert (out == i*i*(i+1)//2).all().item()
"""
        with tempfile.TemporaryDirectory() as tmp, patch.dict(os.environ, {"METALPORT_MPS_GRAPH": "1"}):
            script = Path(tmp) / "model.py"
            script.write_text(source)
            with use_compiler():
                for mode in ("source", "dynamic"):
                    result = run_script(script, [], placement=mode)
                    self.assertEqual(result["calls"]["cuda_graph/graph"], 1)
                    self.assertNotIn("cuda_graph/eager", result["calls"])

    @torch.inference_mode()
    def test_linears(self):
        for bias in (False, True):
            x = torch.randn((5, 17), device="mps")
            layers = torch.nn.Sequential(torch.nn.Linear(17, 23, bias=bias),
                                         torch.nn.SiLU(), torch.nn.Linear(23, 13, bias=bias)).to("mps")
            g = CUDAGraph()
            with graph(g):
                out = layers(x)
            for _ in range(4):
                x.normal_()
                layers[0].weight.normal_()
                g.replay()
                torch.testing.assert_close(out, layers(x), atol=2.e-5, rtol=2.e-5)

    @torch.inference_mode()
    def test_batched_linear(self):
        for dtype in (torch.bfloat16, torch.float16, torch.float32):
            for shape in ((1, 7, 17), (2, 3, 4, 17)):
                x = torch.randn(shape, dtype=dtype, device="mps")
                layer = torch.nn.Linear(17, 23, dtype=dtype, device="mps")
                g = CUDAGraph()
                with graph(g):
                    out = layer(x)
                for _ in range(3):
                    x.normal_()
                    g.replay()
                    tol = {torch.bfloat16: .02, torch.float16: .002, torch.float32: 1e-5}[dtype]
                    torch.testing.assert_close(out, layer(x), atol=tol, rtol=tol)

    @torch.inference_mode()
    def test_gelu(self):
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            x = torch.empty(2049, device="mps", dtype=dtype)
            g = CUDAGraph()
            with graph(g):
                exact = torch.nn.functional.gelu(x)
                approx = torch.nn.functional.gelu(x, approximate="tanh")
            for width in (5., 80., 2.5):
                cpu = torch.linspace(-width, width, x.numel()).to(dtype)
                x.copy_(cpu)
                g.replay()
                for y, mode in ((exact, "none"), (approx, "tanh")):
                    ref = torch.nn.functional.gelu(cpu.float(), approximate=mode).to(dtype)
                    torch.testing.assert_close(y.cpu(), ref, rtol=torch.finfo(dtype).eps, atol=2e-6)
                if width == 5.:
                    self.assertFalse(torch.equal(exact, approx))

    @torch.inference_mode()
    def test_attention_and_norm(self):
        attention = torch.nn.functional.scaled_dot_product_attention
        norm = torch.nn.functional.rms_norm
        torch.manual_seed(2217)
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            for m, n, d in ((1, 17, 128), (33, 33, 64), (9, 6, 32)):
                q = torch.empty((2, 3, m, d), device="mps", dtype=dtype)
                k = torch.empty((2, 3, n, d), device="mps", dtype=dtype)
                v = torch.empty_like(k)
                w = torch.ones(d, device="mps", dtype=dtype)
                g = CUDAGraph()
                with graph(g):
                    r = norm(q, (d,), w, 1.e-5)
                    a = attention(r, k, v)
                    b = attention(q, k, v, is_causal=True)
                for _ in range(3):
                    for t in (q, k, v, w):
                        t.normal_()
                    g.replay()
                    x, y, z, u = (t.cpu().float() for t in (q, k, v, w))
                    ref = norm(x, (d,), u, 1.e-5).to(dtype)
                    refs = [ref, attention(ref.float(), y, z), attention(x, y, z, is_causal=True)]
                    for out, want in zip((r, a, b), refs):
                        tol = {torch.bfloat16: .015, torch.float16: .002, torch.float32: 1e-5}[dtype]
                        torch.testing.assert_close(out.cpu().float(), want.float(), atol=tol, rtol=tol)

        for f in (lambda: attention(q, k, v, dropout_p=.1),
                  lambda: attention(q, k, v, scale=.125),
                  lambda: attention(q, k, v, attn_mask=w),
                  lambda: norm(q, (d,), w)):
            with self.assertRaises(Unsupported), graph(CUDAGraph()):
                f()

    @torch.inference_mode()
    @patch("metalport.graph._stage_input_silu", return_value=True)
    def test_input_silu_snapshot(self, _):
        from metalport.graph import capture

        for dtype in (torch.float16, torch.float32, torch.bfloat16):
            x = torch.zeros(173, dtype=dtype, device="mps")
            def step():
                a = torch.nn.functional.silu(x)
                b = torch.nn.functional.silu(x)
                return a, a + b

            g, (y, z) = capture(step)
            self.assertEqual(len(g._capture.silu_inputs), 1)
            for _ in range(3):
                x.normal_()
                g.replay()
                expected = torch.nn.functional.silu(x)
                self.assertTrue(torch.equal(y, expected))
                self.assertTrue(torch.equal(z, expected + expected))
            g.reset()
            # A post-write activation must read the new value.
            shift = torch.ones_like(x)
            with graph(g):
                x.add_(shift)
                after = torch.nn.functional.silu(x)
            self.assertFalse(g._capture.silu_inputs)
            x.zero_()
            g.replay()
            torch.testing.assert_close(after, torch.nn.functional.silu(x))

    @torch.inference_mode()
    def test_silu_decode_rounding(self):
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            x = torch.empty((1, 1, 3072), device="mps", dtype=dtype)
            g = CUDAGraph()
            gate = torch.linspace(-2., 3., x.numel()).to("mps", dtype).view_as(x).clone()
            with graph(g):
                y = torch.nn.functional.silu(x)
                product = y * gate
            for width in (1., 5., 16.):
                x.copy_(torch.linspace(-width, width, x.numel()).view_as(x))
                g.replay()
                ref = torch.nn.functional.silu(x)
                torch.testing.assert_close(y, ref, atol=0, rtol=0)
                torch.testing.assert_close(product, ref * gate, atol=0, rtol=0)
