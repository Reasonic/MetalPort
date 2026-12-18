"""Differentiable MPS attention compared with independent FP64 gradients."""

from pathlib import Path
from types import ModuleType
import tempfile
import unittest

import torch
import metalport
from metalport import training
from metalport.attention import flash_attn_func
from metalport.compiler import use_compiler
from metalport.compiler.attention import flex_attention, create_block_mask
from metalport.compiler.attention_math import attention
from metalport.compat import LocalSource
from metalport.runtime import Unsupported


def derivatives(y, xs):
    first = torch.autograd.grad(y.square().sum(), xs, create_graph=True)
    second = torch.autograd.grad(sum(g.square().mean() for g in first), xs)
    return [t.detach().cpu().double() for t in (y, *first, *second)]


@unittest.skipUnless(torch.backends.mps.is_available(), "requires MPS")
class Differentiable(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(154)

    def test_dropout_and_higher_order(self):
        raw = [torch.randn(2, t, h, 8) for t, h in [(7, 4), (5, 2), (5, 2)]]
        gpu = [x.to("mps").requires_grad_() for x in raw]
        cpu = [x.double().requires_grad_() for x in raw]
        slopes = torch.rand(2, 4)
        torch.mps.manual_seed(572)
        keep = (
            torch.nn.functional.dropout(torch.ones(2, 4, 7, 5, device="mps"), p=0.25)
            .cpu()
            .double()
        )
        q, k, v = [x.transpose(1, 2) for x in cpu]
        delta = torch.arange(5) - torch.arange(7)[:, None] + 2
        logits = (q @ k.repeat_interleave(2, 1).transpose(-1, -2)) * (0.25 / 1.7)
        logits = 1.7 * logits.tanh() - slopes.double()[..., None, None] * delta.abs()
        logits = logits.masked_fill((delta > 0) | (delta < -3), -torch.inf)
        probs = logits[:, :, 2:].softmax(-1) * keep[:, :, 2:]
        ref = (probs @ v.repeat_interleave(2, 1)).transpose(1, 2)
        ref = torch.nn.functional.pad(ref, (0, 0, 0, 0, 2, 0))
        expected = derivatives(ref, cpu)
        with use_compiler(), training.enable(attention_math=True) as state:

            def run():
                return flash_attn_func(
                    *gpu,
                    causal=True,
                    dropout_p=0.25,
                    softmax_scale=0.25,
                    window_size=(3, -1),
                    softcap=1.7,
                    alibi_slopes=slopes.to("mps"),
                )

            torch.mps.manual_seed(572)
            out = run()
            self.assertTrue(torch.equal(out[:, :2], torch.zeros_like(out[:, :2])))
            actual = derivatives(out, gpu)
            self.assertFalse(torch.equal(out, run()))
            torch.mps.manual_seed(572)
            self.assertTrue(torch.equal(out, run()))
            self.assertEqual(state.counts["compiler/attention_dropout"], 3)
        for x, y in zip(actual, expected):
            torch.testing.assert_close(x, y, rtol=3e-5, atol=1e-5)

    def test_flex_block_derivatives(self):
        raw = [torch.randn(1, 2, n, 8) for n in (19, 23, 23)]
        gpu = [x.to("mps").requires_grad_() for x in raw]
        cpu = [x.double().requires_grad_() for x in raw]

        def visible(b, h, i, j):
            return (i >= j) & (i - j < 14)

        def score(s, b, h, i, j):
            return torch.sin(s) + 0.1 * (i - j)

        q, k, v = cpu
        i, j = torch.arange(19)[:, None], torch.arange(23)
        z = score((q @ k.transpose(-1, -2)) * 0.25, 0, 0, i, j).masked_fill(
            ~visible(0, 0, i, j), -torch.inf
        )
        expected = derivatives(z.softmax(-1) @ v, cpu)
        with use_compiler(), training.enable(attention_math=True):
            blocks = create_block_mask(
                visible, 1, 1, 19, 23, device="mps", BLOCK_SIZE=8
            )
            out, lse = flex_attention(
                *gpu, score_mod=score, block_mask=blocks, scale=0.25, return_lse=True
            )
            actual = derivatives(out, gpu)
        torch.testing.assert_close(
            lse.cpu(), z.logsumexp(-1).float(), atol=1e-5, rtol=1e-5
        )
        for x, y in zip(actual, expected):
            torch.testing.assert_close(x, y, rtol=3e-5, atol=1e-5)

    def test_limits(self):
        x = torch.zeros(1, 1, 3, 8, device="mps")
        with self.assertRaises(Unsupported):
            attention(x, x, x)
        with use_compiler(), training.enable(attention_math=True):
            for p in (1.0, -0.5, float("nan")):
                with self.assertRaises(Unsupported):
                    attention(x, x, x, dropout=p)
            z = x[:, :, :1].expand(1, 1, 65536, 8)
            with self.assertRaises(Unsupported):
                attention(z, z, z)

    @torch.inference_mode()
    def test_assert_scope(self):
        with (
            tempfile.TemporaryDirectory() as root,
            use_compiler(),
            metalport.enable(root=Path(root)) as state,
        ):
            path = Path(root).resolve() / "wrapper.py"
            path.write_text("""
from flash_attn import flash_attn_qkvpacked_func as flash
def allowed(x):
    assert x.is_cuda
    return flash(x)
def other(x):
    assert x.is_cuda
    return x
def side_effect(x):
    assert x.is_cuda
    x.data_ptr()
    return flash(x)
def branch(x):
    if x.is_cuda:
        return flash(x)
    return None
""")
            mod = ModuleType("wrapper")
            LocalSource("wrapper", path, state).exec_module(mod)
            x = torch.randn(1, 7, 3, 2, 16, device="mps")
            self.assertEqual(mod.allowed(x).shape, (1, 7, 2, 16))
            self.assertIsNone(mod.branch(x))
            for fn in (mod.other, mod.side_effect):
                with self.assertRaises(AssertionError):
                    fn(x)
            with self.assertRaises(AssertionError):
                mod.allowed(x.cpu())
            mod.flash = lambda arg: arg
            with self.assertRaises(AssertionError):
                mod.allowed(x)

    def test_transformers_scope(self):
        try:
            import transformers as hf
        except ImportError:
            self.skipTest("requires Transformers")
        if not hf.__version__.startswith(("4.57.", "5.25.")):
            self.skipTest("requires a tested Transformers version")
        from transformers import DistilBertModel, PreTrainedModel

        def make(backend):
            config = hf.DistilBertConfig(
                vocab_size=41,
                n_layers=2,
                dim=32,
                hidden_dim=64,
                n_heads=2,
                attention_dropout=0.2,
                attn_implementation=backend,
            )
            return DistilBertModel(config).train().to("mps")

        before = PreTrainedModel._check_and_adjust_attn_implementation
        with (
            tempfile.TemporaryDirectory() as root,
            use_compiler(),
            training.enable(root=root, attention_math=True) as state,
        ):
            x = torch.arange(12, device="mps")[None]
            net = make("flash_attention_2")
            net(x).last_hidden_state[..., 0].sum().backward()
            self.assertEqual(state.counts["compiler/attention_dropout"], 2)
            make("sdpa")(x)
            self.assertEqual(state.counts["compiler/hf_sdpa"], 2)
        self.assertIs(PreTrainedModel._check_and_adjust_attn_implementation, before)
        self.assertFalse(getattr(net.forward, "_mp_sdpa", False))
        self.assertTrue(torch.isfinite(net(x).last_hidden_state).all())
