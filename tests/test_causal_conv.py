"""Check causal-convolution adapters against explicit weight taps and token streams."""

import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from torch.nn import functional as F

from metalport.causal_conv import (
    causal_conv1d_fn as prefill,
    causal_conv1d_update as update,
)
from metalport.compat import run_script
from metalport.runtime import Unsupported


class Convolution(unittest.TestCase):
    device = "cpu"

    def setUp(self):
        torch.manual_seed(8402)
        self.x = torch.randn(3, 9, 8, device=self.device).transpose(1, 2)
        self.w = torch.randn(8, 4, device=self.device)
        self.bias = torch.randn(8, device=self.device)

    def test_incremental(self):
        x, w, b = self.x, self.w, self.bias
        state = torch.randn(3, 8, 3, device=self.device)
        expected = F.silu(F.conv1d(torch.cat((state, x), -1), w[:, None], b, groups=8))
        for n in (1, 2, 5):
            dest = torch.zeros_like(state)
            y, s = prefill(
                x[..., :n],
                w,
                b,
                initial_states=state,
                return_final_states=True,
                final_states_out=dest,
                activation="swish",
            )
            self.assertIs(s, dest)
            y2 = update(x[..., n], s, w, b, "silu")
            y3 = update(x[..., n + 1 :], s, w, b, "silu")
            torch.testing.assert_close(torch.cat((y, y2[..., None], y3), -1), expected)
            self.assertTrue(torch.equal(s, x[..., -3:]))
            _, t = prefill(x[..., :n], w, return_final_states=True)
            self.assertTrue(
                torch.equal(t, F.pad(x[..., :n], (max(3 - n, 0), 0))[..., -3:])
            )
            t.zero_()
            self.assertTrue(x[..., :n].abs().sum() > 0)

    def test_packed(self):
        x, w, b = self.x, self.w, self.bias
        labels = torch.tensor([0, 0, 0, 1, 1, 2, 2, -1, -1], device=self.device).repeat(
            3, 1
        )
        start = torch.randn(3, 8, 3, device=self.device)
        expected = torch.cat(
            (
                prefill(x[..., :3], w, b, initial_states=start),
                prefill(x[..., 3:5], w, b),
                prefill(x[..., 5:7], w, b),
                torch.zeros_like(x[..., :2]),
            ),
            -1,
        )
        actual = prefill(x, w, b, seq_idx=labels, initial_states=start)
        torch.testing.assert_close(actual, expected)
        with self.assertRaises(Unsupported):
            prefill(x, w, seq_idx=labels, return_final_states=True)

    def test_rings_and_indirection(self):
        for size in (3, 5, 11):
            x, w = self.x, self.w
            rows = torch.tensor([2, 0, 4], dtype=torch.int32, device=self.device)
            pos = torch.tensor(
                [0, size + 1, 2**31 - 1], dtype=torch.int32, device=self.device
            )
            initial = torch.randn(6, 8, size, device=self.device)
            for ring in (None, pos):
                state = initial.clone()
                out = update(x, state, w, cache_seqlens=ring, conv_state_indices=rows)
                for i, k in enumerate(rows.tolist()):
                    start = 0 if ring is None else pos.tolist()[i] % size
                    stream = torch.roll(initial[k], -start, -1)
                    want = prefill(
                        x[i : i + 1], w, initial_states=stream[None, ..., -3:]
                    )
                    torch.testing.assert_close(out[i], want[0])
                    stream = torch.cat((stream, x[i]), -1)[..., -size:]
                    new = (
                        stream
                        if ring is None
                        else torch.roll(stream, start + x.shape[-1], -1)
                    )
                    self.assertTrue(torch.equal(state[k], new))
                for k in (1, 3, 5):
                    self.assertTrue(torch.equal(state[k], initial[k]))

    def test_invalid_no_writes(self):
        x, w = self.x, self.w
        s = torch.randn(3, 8, 4, device=self.device)
        before = s.clone()
        for mode in (
            dict(activation="relu"),
            dict(conv_state_indices=[0, 1, 1]),
            dict(conv_state_indices=[0, 1, 3]),
            dict(cache_seqlens=[0, -1, 3]),
        ):
            inputs = {
                k: torch.tensor(v, device=self.device) if isinstance(v, list) else v
                for k, v in mode.items()
            }
            with self.assertRaises(Unsupported):
                update(x, s, w, **inputs)
            self.assertTrue(torch.equal(s, before))
        for state in (x[..., :3], s[:1].expand_as(s), s[..., :2]):
            with self.assertRaises(Unsupported):
                update(x, state, w)

    def test_grad(self):
        x = self.x.requires_grad_()
        w = self.w.requires_grad_()
        y, s = prefill(x, w, return_final_states=True)
        grads = torch.autograd.grad(y.sum() + s.sum(), (x, w))
        gold = (F.pad(x, (3, 0)).unfold(-1, 4, 1) * w[:, None, :]).sum() + x[
            ..., -3:
        ].sum()
        for actual, expected in zip(grads, torch.autograd.grad(gold, (x, w))):
            torch.testing.assert_close(actual, expected)

    def test_route(self):
        code = """from causal_conv1d import causal_conv1d_fn, causal_conv1d_update
import torch
x=torch.ones(1,8,4,device="cuda")
w=torch.ones(8,3,device="cuda")
y,s=causal_conv1d_fn(x,w,return_final_states=True)
assert torch.equal(y[..., -1],causal_conv1d_update(x[..., 0],s,w))
"""
        with TemporaryDirectory() as d:
            path = Path(d) / "route.py"
            path.write_text(code)
            r = run_script(path, [], device=self.device)
            for event in ("prefill", "update"):
                self.assertEqual(r["calls"]["causal_conv1d/" + event], 1)
            self.assertEqual(code, path.read_text())


@unittest.skipUnless(torch.backends.mps.is_available(), "requires MPS")
class ConvolutionMPS(Convolution):
    device = "mps"
