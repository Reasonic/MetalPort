"""Route selection, exact dense outputs and independent decode references."""

import unittest
from unittest.mock import patch

import torch
import torch.nn.functional as F

from metalport import sdpa_layout
from metalport.attention import flash_attn_func
from metalport.compiler.attention import compile_attention
from metalport.compiler import hf_backend
from metalport.runtime import session


@unittest.skipUnless(torch.backends.mps.is_available(), "requires MPS")
class AttentionRoutes(unittest.TestCase):
    @torch.inference_mode()
    def test_unmasked_dense(self):
        gen = torch.Generator().manual_seed(401)
        for b, h, m, n, d in [
            (1, 8, 512, 512, 64),
            (2, 4, 512, 320, 128),
            (1, 12, 384, 389, 80),
            (1, 8, 512, 512, 32),
            (2, 4, 512, 512, 96),
        ]:
            for interleaved in (True, False):

                def draw(size):
                    x = torch.randn((b, size + 2, h, d), generator=gen).to("mps")
                    x = x[:, 1 : 1 + size].transpose(1, 2)
                    return x if interleaved else x.contiguous()

                q, k, v = draw(m), draw(n), draw(n)
                ref = F.scaled_dot_product_attention(q, k, v)
                with session("mps") as counts:
                    y = sdpa_layout.checked(q, k, v)
                    self.assertEqual(counts["attention/dense_fp32"], 1)
                    self.assertTrue(
                        torch.equal(y, ref),
                        (b, h, m, n, d, interleaved, (y - ref).abs().max()),
                    )

    def test_exclusions(self):
        q = torch.randn(1, 4, 512, 64, device="mps")
        with patch.object(sdpa_layout, "SDPA", return_value=q) as original:
            self.assertIs(sdpa_layout.checked(q, q, q), q)
            with torch.inference_mode(), patch.dict("os.environ", METALPORT_TILED_ATTENTION="0"):
                for kw in (
                    dict(scale=0.4),
                    dict(dropout_p=0.1),
                    dict(is_causal=True),
                    dict(attn_mask=q),
                    dict(enable_gqa=True),
                    dict(extra=None),
                ):
                    sdpa_layout.checked(q, q, q, **kw)
                    original.assert_called_with(q, q, q, **kw)
                for x in (
                    q.half(),
                    q[:, :, :128],
                    q[..., ::2],
                    q.expand(33, -1, -1, -1),
                ):
                    sdpa_layout.checked(x, x, x)
                    original.assert_called_with(x, x, x)

    def test_grouped_flash_suffix(self):
        gen = torch.Generator().manual_seed(402)
        for dtype in (torch.float32, torch.float16):
            for m, causal in ((1, True), (4, True), (3, False), (8, True)):
                q = torch.randn(2, m, 8, 64, generator=gen).to(dtype)
                kv = torch.randn(2, 1035, 2, 2, 64, generator=gen).to(dtype)
                k, v = kv[:, 2:-2].unbind(2)
                mask = (
                    torch.arange(k.size(1))
                    <= torch.arange(k.size(1) - m, k.size(1))[:, None]
                    if causal
                    else None
                )
                gold = F.scaled_dot_product_attention(
                    *[t.transpose(1, 2).double() for t in (q, k, v)],
                    attn_mask=mask,
                    enable_gqa=True,
                    scale=0.2,
                )
                with (
                    session("mps") as counts,
                    patch("metalport.attention._expand", side_effect=AssertionError),
                ):
                    a, b = kv.to("mps")[:, 2:-2].unbind(2)
                    result = flash_attn_func(
                        q.to("mps"), a, b, causal=causal, softmax_scale=0.2
                    )
                    self.assertEqual(counts["attention/flash_grouped"], 1)
                    self.assertTrue(result.is_contiguous())
                    err = (
                        result.cpu().double().transpose(1, 2) - gold
                    ).norm() / gold.norm()
                    self.assertLess(err, 1e-5 if dtype == torch.float32 else 1e-3)

    def test_direct_interval(self):
        gen = torch.Generator().manual_seed(403)
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            for n in (7, 128, 129):
                q, k, v = [
                    torch.randn(2, h, length, 64, generator=gen).to("mps", dtype)
                    for h, length in ((4, 4), (2, n), (2, n))
                ]
                mask = torch.ones(2, 1, 1, n, dtype=torch.bool, device="mps")
                mask[0, :, :, -2:] = False
                mask[1] = False
                with session("mps") as counts:
                    out = hf_backend._run(q, k, v, mask, None, True)
                    ref, _ = hf_backend._kernel(True, n - 4)(
                        q, k, v, mask=mask, aux=True
                    )
                    ref = ref.masked_fill(~mask[..., -4:].transpose(-1, -2), 0)
                    self.assertTrue(torch.equal(out, ref), (dtype, n))
                    self.assertEqual(counts["attention/single_interval"], int(n <= 128))

    def test_modifiers_never_share(self):
        with session("mps") as counts:
            q = torch.ones(1, 8, 1, 64, device="mps")
            k = torch.ones(1, 2, 1024, 64, device="mps")
            v = torch.zeros_like(k)
            v[:, :, 0] = 1
            op = compile_attention(mask_mod=lambda b, h, i, j: j == 0)
            self.assertTrue(torch.equal(op(q, k, v), q))
            self.assertEqual(counts["attention/shared_kv_heads"], 0)
            self.assertTrue(torch.equal(compile_attention()(q, k, v), q / 1024))
            self.assertEqual(counts["attention/shared_kv_heads"], 1)
