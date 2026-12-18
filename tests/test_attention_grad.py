"""Compiled attention, first derivatives and cache layout invariants."""

from pathlib import Path
import tempfile
from types import ModuleType
import unittest

import torch
import metalport
from metalport import training
from metalport.attention import flash_attn_with_kvcache
from metalport.compiler import compile_attention, use_compiler
from metalport.compiler.attention import flex_attention
from metalport.compat import LocalSource
from metalport.runtime import Unsupported
from validation.round133.attention import case


@unittest.skipUnless(torch.backends.mps.is_available(), "MPS required")
class AttentionGrad(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(133)

    def test_activation_programs(self):
        from benchmarks.field.gradients import ACTIVATIONS, check, config
        for i, mode in enumerate(ACTIVATIONS):
            cfg = config(47 + i)
            cfg.update(mode=mode, b=1, h=4, g=2, m=9, n=35, d=31, dv=11,
                       dtype="float32", bias="matrix", aux=True, strided=True)
            check(cfg, 47 + i, precise_scores=True)

    def test_nonunit_singleton_stride(self):
        from benchmarks.field.gradients import check, config
        cfg = config(8951005)
        cfg["mode"] = "lower"
        self.assertEqual((cfg["dv"], cfg["n"], cfg["strided"]), (1, 1, True))
        check(cfg, 8951005, precise_scores=True)

    def test_grouped_bias(self):
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            case(dtype, 17, 129, 32, 13, "bias")
            case(dtype, 11, 31, 17, 33, "bool")

    def test_block_mask(self):
        from torch.nn.attention.flex_attention import create_block_mask

        mask = create_block_mask(
            lambda b, h, i, j: i >= j, 1, 1, 32, 32, device="cpu", BLOCK_SIZE=16
        )
        slopes = torch.tensor([0.1, 0.3], device="mps")
        x = [
            torch.randn(1, h, 32, 16, device="mps", requires_grad=True)
            for h in (2, 1, 1)
        ]
        out, lse = flex_attention(
            *x,
            lambda s, b, h, i, j: s - slopes[h] * (i - j),
            mask,
            enable_gqa=True,
            return_lse=True,
        )
        (out.sum() + lse.sum()).backward()
        a, b, c = [t.detach().cpu().requires_grad_() for t in x]
        pos = torch.arange(32)
        dist = pos[:, None] - pos
        scores = (a @ b.mT / 4 - slopes.cpu()[:, None, None] * dist).masked_fill(
            dist < 0, -torch.inf
        )
        ref = scores.softmax(-1) @ c
        (ref.sum() + scores.logsumexp(-1).sum()).backward()
        for u, v in zip(x, [a, b, c]):
            torch.testing.assert_close(u.grad.cpu(), v.grad, atol=2e-5, rtol=2e-5)

    def test_piecewise_score_cancellation(self):
        # All three nonzero terms land on lane zero. A single accumulator
        # drops the unit residual and would put the first edge inside the clip.
        q=torch.ones(1,1,1,128,device="mps")
        k=torch.zeros(1,1,3,128)
        k[0,0,0,[0,32,64]]=torch.tensor([2.**28,1.,-2.**28])
        k[0,0,1,0]=.5
        k=k.to("mps")
        v=torch.tensor([1.,2.,4.],device="mps").view(1,1,3,1)
        for fn in (lambda s,b,h,i,j:s.clamp(-.5,.5),
                   lambda s,b,h,i,j:torch.clamp(s,min=-.5,max=.5)):
            bias=torch.zeros(1,3,device="mps",requires_grad=True)
            out=compile_attention(fn)(q,k,v,mask=bias,scale=1.)
            out.sum().backward()
            raw=torch.tensor([1.,.5,0.],requires_grad=True)
            ref=(raw.clamp(-.5,.5).softmax(0)*v.cpu().flatten()).sum()
            ref.backward()
            torch.testing.assert_close(out.cpu().squeeze(),ref)
            torch.testing.assert_close(bias.grad.cpu().flatten(),raw.grad)
        for bad in (lambda s,b,h,i,j:s.clamp(min=s),
                    lambda s,b,h,i,j:s.clamp(max=float("nan"))):
            with self.assertRaises(Unsupported):compile_attention(bad)

    def test_partial_grads_and_offset(self):
        for i in range(4):
            x = [torch.zeros(1, 1, n, 8, device="mps") for n in (2, 17, 17)]
            x[2].copy_(torch.randn_like(x[2]))
            mask = torch.full((2, 17), 1.0e6, device="mps")
            t = (*x, mask)[i].requires_grad_()
            out = compile_attention()(*x, mask=mask)
            out.sum().backward()
            ref = [
                torch.zeros_like(x[0]),
                torch.zeros_like(x[1]),
                torch.full_like(x[2], 2 / 17),
                ((x[2] - x[2].mean(2, keepdim=True)).sum(-1) / 17)
                .reshape(1, 17)
                .expand(2, 17),
            ]
            torch.testing.assert_close(t.grad, ref[i], atol=1e-6, rtol=1e-6)

    def test_invalid_backward(self):
        x = torch.randn(1, 1, 4, 8, device="mps", requires_grad=True)
        bias = torch.randn(4, device="mps")
        out = compile_attention(lambda s, b, h, i, j: s + bias[j])(x, x, x)
        bias.add_(1)
        with self.assertRaisesRegex(RuntimeError, "modified"):
            out.sum().backward()
        _, stats = compile_attention()(x, x, x, aux=True)
        stats[..., 1].sum().backward()
        ref = x.detach().clone().requires_grad_()
        ((ref @ ref.mT) * (8 ** -0.5)).amax(-1).sum().backward()
        torch.testing.assert_close(x.grad, ref.grad, atol=2e-6, rtol=2e-6)
        with self.assertRaisesRegex(Unsupported, "scratch"):
            compile_attention()(
                x.expand(1, 1025, 4, 8),
                x.expand(1, 1, 4, 8).repeat(1, 1, 1025, 1),
                x.repeat(1, 1, 1025, 1),
                mask=torch.zeros(1, 4100, device="mps", requires_grad=True),
            )

    def test_training_project(self):
        with (
            tempfile.TemporaryDirectory() as root,
            use_compiler(),
            training.enable(root=root) as state,
        ):
            path = Path(root).resolve() / "model.py"
            path.write_text("""import torch
from torch.nn.attention.flex_attention import flex_attention
w=torch.randn(8,24,device='cuda',requires_grad=True)
q,k,v=(torch.randn(1,2,9,8,device='cuda')@w).chunk(3,-1)
out=flex_attention(q,k,v,score_mod=lambda s,b,h,i,j:torch.tanh(s))
out.square().mean().backward()
""")
            module = ModuleType("model")
            module.__file__ = str(path)
            LocalSource("model", path, state).exec_module(module)
            self.assertTrue(module.w.grad.is_mps and module.w.grad.norm().item() > 0)
            self.assertTrue(state.counts["compiler/attention_autograd"])

    @torch.inference_mode()
    def test_strided_rotary_append(self):
        with use_compiler(), metalport.enable("mps"):
            q, k, v = [torch.randn(1, 3, h, 32, device="mps") for h in (4, 2, 2)]
            theta = torch.randn(520, 8, device="mps")
            for interleave in (True, False):
                base = [torch.randn(2, 2, 256, 64, device="mps") for _ in range(2)]
                before = [x.clone() for x in base]
                cache = [x.transpose(1, 2)[..., 1::2] for x in base]
                dense = [x.contiguous() for x in cache]

                def run(pair):
                    return flash_attn_with_kvcache(
                        q,
                        *pair,
                        k,
                        v,
                        theta.cos(),
                        theta.sin(),
                        255,
                        block_table=torch.tensor(
                            [[1, 0]], device="mps", dtype=torch.int32
                        ),
                        rotary_interleaved=interleave,
                        causal=True,
                        window_size=(17, 0),
                        softcap=2.0,
                        return_softmax_lse=True,
                    )

                out = run(cache)
                ref = run(dense)
                for a, b in zip((*out, *cache), (*ref, *dense)):
                    torch.testing.assert_close(a, b, atol=2e-5, rtol=2e-5)
                for x, y in zip(base, before):
                    self.assertTrue(torch.equal(x[..., ::2], y[..., ::2]))
                snapshot = base[1].clone()
                with self.assertRaises(Unsupported):
                    run([cache[0][:, :1].expand_as(cache[0]), cache[1]])
                self.assertTrue(torch.equal(snapshot, base[1]))
