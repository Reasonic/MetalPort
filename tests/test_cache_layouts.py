"""Cache views with padding, zero strides and interleaved heads."""

import unittest
from unittest.mock import patch

import torch

from metalport.infer_paged import _cache_view
from metalport.runtime import session
from metalport.sdpa_layout import checked


class StorageSpan(unittest.TestCase):
    def test_prefix_does_not_copy(self):
        base = torch.arange(2 * 4 * 40 * 8).view(2, 4, 40, 8)
        for t in (base[:, :, 3:15], base.transpose(1, 2)[:, ::2], base[:1].expand(3, -1, -1, -1)):
            buf, strides = _cache_view(t)
            self.assertEqual(base.data_ptr(), buf.data_ptr())
            self.assertEqual(tuple(t.stride()[:3]), strides)
            self.assertEqual(buf[-1], t[-1, -1, -1, -1])
        self.assertIsNone(_cache_view(base[..., ::2]))

    def test_overflow_and_singleton_stride(self):
        # Meta views exercise 32-bit address limits with no large allocation.
        t = torch.empty((2**31 + 1,), device="meta")
        self.assertIsNone(_cache_view(t.as_strided((2, 1, 1, 1), (2**31, 1, 1, 1))))
        x = t.as_strided((1, 1, 16, 8), (2**32, 128, 8, 1))
        self.assertEqual(_cache_view(x)[1], (0, 0, 8))


@unittest.skipUnless(torch.backends.mps.is_available(), "requires MPS")
class CacheLayouts(unittest.TestCase):
    @torch.inference_mode()
    def test_mixed_and_broadcast(self):
        gen = torch.Generator().manual_seed(124)

        def draw(*shape):
            return torch.randn(*shape, generator=gen)

        for dt in (torch.float16, torch.bfloat16):
            for m, d, dv in ((1, 64, 64), (3, 96, 96), (4, 128, 64), (6, 48, 80)):
                n = 1031
                q = draw(2, 6, m, d).to(dt)
                key = draw(2, n + 5, 2, 2, d).to(dt)
                val = draw(1, 2, n * 2 + 1, dv).to(dt)
                k = key[:, 2 : 2 + n, :, 0].transpose(1, 2)
                v = val[:, :, 1::2].expand(2, -1, -1, -1)
                key[:, :2] = torch.nan
                key[:, 2 + n :] = torch.nan
                key[:, :, :, 1] = torch.nan
                val[:, :, ::2] = torch.nan
                kt = key.to("mps")[:, 2 : 2 + n, :, 0].transpose(1, 2)
                vt = val.to("mps")[:, :, 1::2].expand(2, -1, -1, -1)
                for mask in (None, draw(1, 6, m, n) > 0, draw(m, n)):
                    if mask is not None:
                        mask[..., 0, :] = False if mask.dtype == torch.bool else -torch.inf
                    gold = torch.nn.functional.scaled_dot_product_attention(
                        q.double(),
                        k.double().repeat_interleave(3, 1),
                        v.double().repeat_interleave(3, 1),
                        mask
                        if mask is None
                        else mask.to(torch.bool if mask.dtype == torch.bool else torch.float64),
                    )
                    opt = dict(enable_gqa=True, attn_mask=None if mask is None else mask.to("mps"))
                    x = q.to("mps")
                    with (
                        session("mps") as counts,
                        patch(
                            "metalport.sdpa_layout.SDPA", side_effect=AssertionError("delegated")
                        ),
                    ):
                        y = checked(x, kt, vt, **opt)
                    self.assertEqual(counts["attention/strided_cache"], 1)
                    self.assertTrue(
                        torch.equal(y, checked(x, kt.contiguous(), vt.contiguous(), **opt))
                    )
                    torch.testing.assert_close(y.cpu().double(), gold, atol=0.0006, rtol=0.004)

    @torch.inference_mode()
    def test_unbatched_and_head_boundaries(self):
        for dt in (torch.float16, torch.bfloat16):
            for ratio, d, n in (
                (2, 96, 2048),
                (3, 64, 2048),
                (4, 128, 2051),
                (7, 64, 4099),
                (8, 128, 4096),
            ):
                q = torch.randn(2 * ratio, 1, d, device="mps", dtype=dt)
                storage = torch.randn(2, n + 9, 2, d, device="mps", dtype=dt)
                k, v = storage[:, 4 : 4 + n].unbind(2)
                with session("mps") as counts:
                    out = checked(q, k, v, enable_gqa=True)
                self.assertEqual(counts["attention/unbatched_short"], 1)
                self.assertEqual(counts["attention/shared_kv_heads"], 1)
                with patch("metalport.infer_paged._head_tile", return_value=None):
                    gold = checked(
                        q[None], k[None].contiguous(), v[None].contiguous(), enable_gqa=True
                    )
                self.assertTrue(torch.equal(out, gold[0]))

    @torch.inference_mode()
    def test_shared_and_distinct_head_masks(self):
        dtype = torch.float16
        q = torch.zeros((2, 16, 1, 64), device="mps", dtype=dtype)
        k = torch.zeros((2, 4, 1027, 64), device="mps", dtype=dtype)
        v = torch.full_like(k, torch.nan)
        v[:, :, 0] = 3
        v[:, :, 1] = 5
        for per_head in (False, True):
            mask = torch.zeros((2, 16 if per_head else 1, 1, 1027), device="mps", dtype=torch.bool)
            mask[0, :, 0, 1] = True
            if per_head:
                mask[0, 1::2, 0, 1] = False
                mask[0, 1::2, 0, 0] = True
            with session("mps") as counts:
                y = checked(q, k, v, mask.expand(2, 16, 1, 1027), enable_gqa=True)
            self.assertEqual(counts["attention/shared_kv_heads"], int(not per_head))
            self.assertTrue((y[0, ::2] == 5).all())
            self.assertTrue((y[0, 1::2] == (3 if per_head else 5)).all())
            self.assertFalse(y[1].count_nonzero())

    @torch.inference_mode()
    def test_compiled_strided(self):
        from metalport.compiler import compile_attention

        def causal(b, h, q, k):
            return k <= q + 100

        fn = compile_attention(mask_mod=causal)
        q = torch.randn(2, 6, 5, 32, device="mps")
        data = torch.randn(2, 2, 444, 2, 32, device="mps")
        k, v = data[:, :, 2::2].unbind(3)
        y = fn(q, k, v)
        self.assertTrue(torch.equal(y, fn(q, k.contiguous(), v.contiguous())))
