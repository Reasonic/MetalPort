"""Attention comparisons independent of model downloads."""

from pathlib import Path
from types import ModuleType
import tempfile
import unittest

import torch
import metalport
from metalport import training
from metalport.attention import (
    flash_attn_func,
    flash_attn_varlen_func,
    flash_attn_with_kvcache,
)
from metalport.compat import LocalSource
from metalport.compiler import use_compiler
from metalport.compiler.attention import compile_attention
from metalport.runtime import Unsupported


def reference(q, k, v, slopes):
    ratio = q.size(2) // k.size(2)
    q = q.transpose(1, 2)
    k, v = [x.transpose(1, 2).repeat_interleave(ratio, dim=1) for x in (k, v)]
    delta = (
        torch.arange(k.size(2))
        - torch.arange(q.size(2))[:, None]
        - (k.size(2) - q.size(2))
    )
    scores = 1.8 * torch.tanh((q @ k.transpose(-1, -2)) * (0.25 / 1.8))
    scores = scores - slopes[..., None, None] * delta.abs()
    scores = scores.masked_fill((delta > 0) | (delta < -6), -torch.inf)
    empty = (scores == -torch.inf).all(dim=-1, keepdim=True)
    weights = scores.masked_fill(empty, 0).softmax(-1).masked_fill(empty, 0)
    return (weights @ v).transpose(1, 2), scores.logsumexp(-1)


def options(slopes):
    return dict(
        causal=True,
        window_size=(6, 1),
        softcap=1.8,
        softmax_scale=0.25,
        alibi_slopes=slopes,
    )


@unittest.skipUnless(torch.backends.mps.is_available(), "Requires MPS")
class AttentionTransfer(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(4180)

    def test_gradients(self):
        for packed in (False, True):
            for dtype in (torch.float32, torch.float16, torch.bfloat16):
                shapes = [(2, 7, 4, 32), (2, 9, 2, 32), (2, 9, 2, 32)]
                if packed:
                    shapes = [(b * t, h, d) for b, t, h, d in shapes]
                cpu = [
                    torch.randn(shape, dtype=dtype).double().requires_grad_()
                    for shape in shapes
                ]
                gpu = [
                    x.detach().to(device="mps", dtype=dtype).requires_grad_()
                    for x in cpu
                ]
                slopes = torch.rand(2, 4)
                if packed:
                    ref = torch.cat(
                        [
                            reference(
                                cpu[0][None, a:b],
                                cpu[1][None, c:d],
                                cpu[2][None, c:d],
                                slopes[i],
                            )[0][0]
                            for i, (a, b, c, d) in enumerate(
                                [(0, 4, 0, 7), (4, 14, 7, 18)]
                            )
                        ]
                    )
                else:
                    ref = reference(*cpu, slopes)[0]
                grad = torch.randn_like(ref).to(dtype).double()
                ref.backward(grad)
                with use_compiler(), training.enable() as state:
                    opts = options(slopes.to("mps"))
                    if packed:
                        q, k = [
                            torch.tensor(row, device="mps", dtype=torch.int32)
                            for row in ([0, 4, 14], [0, 7, 18])
                        ]
                        out = flash_attn_varlen_func(*gpu, q, k, 10, 11, **opts)
                    else:
                        out = flash_attn_func(*gpu, **opts)
                    out.backward(grad.to(device="mps", dtype=dtype))
                    self.assertEqual(state.counts["compiler/flash_training"], 2)
                tol = {
                    torch.float32: 1e-5,
                    torch.float16: 0.003,
                    torch.bfloat16: 0.025,
                }[dtype]
                for x, y in zip(
                    [out, *[t.grad for t in gpu]], [ref, *[t.grad for t in cpu]]
                ):
                    torch.testing.assert_close(x.cpu().double(), y, rtol=tol, atol=tol)

    def test_training_import(self):
        with (
            tempfile.TemporaryDirectory() as root,
            use_compiler(),
            training.enable(root=root) as state,
        ):
            path = Path(root).resolve() / "project.py"
            path.write_text("""import torch
from flash_attn.flash_attn_interface import flash_attn_qkvpacked_func
x = torch.randn(2, 8, 3, 4, 32, device='cuda', requires_grad=True)
flash_attn_qkvpacked_func(x, causal=True).square().mean().backward()
""")
            module = ModuleType("project")
            module.__file__ = str(path)
            LocalSource("project", path, state).exec_module(module)
            self.assertTrue(module.x.grad.is_mps)
            self.assertGreater(module.x.grad.norm().item(), 0)
            self.assertEqual(state.counts["compiler/attention_autograd"], 1)
            with self.assertRaises(Unsupported):
                flash_attn_func(*module.x.unbind(2), dropout_p=0.1)

    @torch.inference_mode()
    def test_leftpad_append(self):
        with use_compiler(), metalport.enable("mps") as state:
            for paged in (False, True):
                for strided in (False, True):
                    q, k, v = [
                        torch.randn(2, 5, h, 32, device="mps") for h in (4, 2, 2)
                    ]
                    shape = (6, 256) if paged else (2, 768)
                    cache = [torch.randn(*shape, 2, 32, device="mps") for _ in range(2)]
                    if strided:
                        cache = [
                            x.transpose(1, 2).contiguous().transpose(1, 2)
                            for x in cache
                        ]
                    table = [[4, 2, 5], [3, 1, 0]]

                    def meta(x):
                        return torch.tensor(x, device="mps", dtype=torch.int32)

                    slopes = torch.rand(2, 4, device="mps")
                    lengths, pads = [510, 269], [265, 5]
                    params = dict(
                        cache_seqlens=meta(lengths),
                        cache_leftpad=meta(pads),
                        block_table=meta(table) if paged else None,
                    )
                    expected = [x.cpu() for x in cache]
                    for i, n in enumerate(lengths):
                        for j in range(5):
                            r, c = divmod(n + j, 256)
                            for t, fresh in zip(expected, (k, v)):
                                t[(table[i][r], c) if paged else (i, n + j)] = fresh[
                                    i, j
                                ].cpu()
                    out, lse = flash_attn_with_kvcache(
                        q,
                        *cache,
                        k,
                        v,
                        **params,
                        **options(slopes),
                        return_softmax_lse=True,
                    )
                    for t, saved in zip(cache, expected):
                        self.assertTrue(torch.equal(t.cpu(), saved))
                    for i, (a, n) in enumerate(zip(pads, lengths)):
                        seq = [
                            (t[table[i]].flatten(0, 1) if paged else t[i])[
                                None, a : n + 5
                            ].double()
                            for t in expected
                        ]
                        y, z = reference(
                            q[i : i + 1].cpu().double(), *seq, slopes[i].cpu()
                        )
                        for actual, target in ((out, y), (lse, z)):
                            torch.testing.assert_close(
                                actual[i].cpu(),
                                target[0].float(),
                                atol=1.0e-5,
                                rtol=1.0e-5,
                            )
            self.assertEqual(state.counts["compiler/physical_cache"], 8)

    @torch.inference_mode()
    def test_leftpad_rotation_and_bad_pad(self):
        with use_compiler(), metalport.enable("mps"):
            q, k, v = [torch.randn(1, 2, h, 32, device="mps") for h in (4, 2, 2)]
            cache = [torch.randn(1, 16, 2, 32, device="mps") for _ in range(2)]
            saved = [x.clone() for x in cache]
            theta = torch.randn(16, 8, device="mps")

            def call(pad):
                return flash_attn_with_kvcache(
                    q,
                    *cache,
                    k,
                    v,
                    theta.cos(),
                    theta.sin(),
                    cache_seqlens=10,
                    causal=True,
                    cache_leftpad=torch.tensor(pad, device="mps", dtype=torch.int32),
                )

            for pad in ([-1], [11], [1, 2]):
                with self.assertRaises(Unsupported):
                    call(pad)
                self.assertTrue(all(torch.equal(x, y) for x, y in zip(cache, saved)))
            out = call([4])
            trimmed = [x[:, 4:].contiguous().clone() for x in saved]
            ref = flash_attn_with_kvcache(
                q,
                *trimmed,
                k,
                v,
                theta[4:].cos(),
                theta[4:].sin(),
                cache_seqlens=6,
                causal=True,
            )
            torch.testing.assert_close(out, ref, atol=1e-5, rtol=1e-5)
            for x, y in zip(cache, trimmed):
                torch.testing.assert_close(x[:, 4:], y)

    @torch.inference_mode()
    def test_long_mask_guard(self):
        with use_compiler(), metalport.enable("mps"):
            x = torch.randn(1, 2, 4, 16, device="mps")
            groups = torch.arange(4, device="mps", dtype=torch.long)
            op = compile_attention(mask_mod=lambda b, h, i, j: groups[i] == groups[j])
            torch.testing.assert_close(op(x, x, x), x)
            for value in (2**31, -(2**31) - 1, 2**40):
                groups[2] = value
                with self.assertRaisesRegex(Unsupported, "32-bit"):
                    op(x, x, x)

    def test_post_cap_bias_gradient(self):
        from metalport.compiler.hf_backend import _kernel

        values = [torch.randn(1, 2, 4, d) for d in (32, 32, 32, 4)]
        cpu = [x.double().requires_grad_() for x in values]
        gpu = [x.to("mps").requires_grad_() for x in values]
        q, k, v, mask = cpu
        s = (q @ k.transpose(-1, -2)) * (0.25 / 1.6)
        ref = (1.6 * torch.tanh(s) + mask).softmax(-1) @ v
        ref.square().sum().backward()
        with use_compiler(), training.enable():
            out = _kernel(False, 0, 1.6)(*gpu[:3], mask=gpu[3], scale=0.25)
            out.square().sum().backward()
        for a, b in zip(gpu, cpu):
            torch.testing.assert_close(
                a.grad.cpu(), b.grad.float(), atol=2e-5, rtol=2e-5
            )

    def test_transformers_training_scope(self):
        try:
            import transformers as hf
        except ImportError:
            self.skipTest("Requires Transformers")
        if not hf.__version__.startswith("4.57."):
            self.skipTest("Requires Transformers 4.57")
        from transformers.models.modernbert import modeling_modernbert as module
        from metalport.compiler.hf_backend import KEY

        def make(dropout):
            config = hf.ModernBertConfig(
                vocab_size=64,
                pad_token_id=0,
                hidden_size=64,
                num_attention_heads=2,
                num_hidden_layers=2,
                intermediate_size=128,
                reference_compile=False,
                attention_dropout=dropout,
                attn_implementation="flash_attention_2",
            )
            return hf.ModernBertModel(config).train().to("mps")

        self.assertNotIn(KEY, module.MODERNBERT_ATTENTION_FUNCTION)
        with (
            tempfile.TemporaryDirectory() as root,
            use_compiler(),
            training.enable(root=root) as state,
        ):
            ids = torch.arange(19, device="mps")[None]
            mask = torch.ones_like(ids, dtype=torch.bool)
            net = make(0.0)
            net(ids, attention_mask=mask).last_hidden_state[:, 0, 3].sum().backward()
            self.assertEqual(state.counts["compiler/attention_autograd"], 2)
            self.assertGreater(net.layers[0].attn.Wqkv.weight.grad.norm().item(), 0)
            with self.assertRaises(Unsupported):
                make(0.2)(ids, attention_mask=mask)
        self.assertNotIn(KEY, module.MODERNBERT_ATTENTION_FUNCTION)
