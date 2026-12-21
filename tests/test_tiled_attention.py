"""Numerical checks for the tiled prefill and fused single-token append."""

import os
from unittest import TestCase, skipUnless
from unittest.mock import patch
import torch
from torch.nn.functional import scaled_dot_product_attention as sdpa
from metalport.attention import (
    block_sparse_attention,
    flash_attn_func,
    flash_attn_with_kvcache,
)
from metalport.runtime import Unsupported, session
from metalport import tiled
from metalport.sdpa_layout import checked


@skipUnless(torch.backends.mps.is_available() and tiled._supported(), "requires a verified SIMD matrix layout")
class TiledAttention(TestCase):
    def setUp(self):
        self.gen = torch.Generator().manual_seed(127)
        policy = patch.dict(os.environ, METALPORT_TILED_ATTENTION="auto")
        policy.start()
        self.addCleanup(policy.stop)

    def draw(self, *shape, dt=torch.float32):
        return torch.randn(*shape, generator=self.gen).to(dt)

    def close(self, actual, ref):
        self.assertTrue(actual.isfinite().all())
        err = (actual.cpu().double() - ref).norm() / ref.norm().clamp_min(1e-10)
        limit = {torch.float32: 1e-5, torch.float16: 0.001, torch.bfloat16: 0.004}
        self.assertLess(float(err), limit[actual.dtype])

    def test_suffix_and_windows(self):
        with session("mps") as counts:
            for dt in (torch.float32, torch.float16, torch.bfloat16):
                for m, n, d, left, right in [
                    (157, 139, 32, 17, 0),
                    (171, 193, 64, -1, 0),
                    (139, 151, 64, 9, 11),
                ]:
                    inputs = [
                        self.draw(2, length, h, d, dt=dt)
                        for length, h in ((m, 6), (n, 2), (n, 2))
                    ]
                    delta = torch.arange(n) - (torch.arange(m)[:, None] + n - m)
                    mask = delta <= right
                    if left >= 0:
                        mask &= delta >= -left
                    ref = sdpa(
                        *(t.transpose(1, 2).double() for t in inputs),
                        attn_mask=mask,
                        enable_gqa=True,
                        scale=0.15,
                    )
                    out = flash_attn_func(
                        *(t.to("mps") for t in inputs),
                        softmax_scale=0.15,
                        causal=right == 0,
                        window_size=(left, right if right else -1),
                    )
                    self.close(out.transpose(1, 2), ref)
                    self.assertTrue(
                        torch.equal(
                            out[:, ~mask.any(1).to("mps")].cpu(),
                            torch.zeros_like(out.cpu()[:, ~mask.any(1)]),
                        )
                    )
            self.assertEqual(counts["attention/tiled"], 9)

    def test_boolean_and_sparse(self):
        m, n, d = 139, 163, 64
        mask = torch.rand(2, 1, m, n, generator=self.gen) > 0.4
        mask[1, :, 0] = False
        for dt in (torch.float32, torch.float16, torch.bfloat16):
            inputs = [
                self.draw(2, h, length, d, dt=dt)
                for length, h in ((m, 4), (n, 2), (n, 2))
            ]
            gpu = [t.to("mps") for t in inputs]
            with session("mps") as counts:
                ref = sdpa(
                    *(t.double() for t in inputs), attn_mask=mask, enable_gqa=True
                )
                out = checked(*gpu, attn_mask=mask.to("mps"), enable_gqa=True)
                self.close(out, ref)
                self.assertTrue((out[1, :, 0] == 0).all())
                self.assertEqual(counts["attention/tiled"], 1)
                if dt == torch.float32:
                    continue
                rows = [[2, 0], [], [1, 2], [1], [0, 1], [2]]
                ptr = [0]
                cols = []
                valid = torch.zeros_like(mask)
                for i, row in enumerate(rows):
                    cols.extend(row)
                    ptr.append(len(cols))
                    for c in row:
                        valid[
                            i // 3,
                            :,
                            i % 3 * 64 : (i % 3 + 1) * 64,
                            c * 64 : (c + 1) * 64,
                        ] = True
                valid &= torch.arange(n) <= torch.arange(m)[:, None] + n - m
                ref = sdpa(
                    *(t.double() for t in inputs), attn_mask=valid, enable_gqa=True
                )

                def indices(x):
                    return torch.tensor(x, dtype=torch.int32, device="mps")

                args = [x.transpose(1, 2) for x in gpu]
                out = block_sparse_attention(
                    *args, indices(ptr), indices(cols), 64, causal=True
                )
                self.close(out.transpose(1, 2), ref)
                self.assertEqual(counts["attention/tiled_sparse"], 1)
                with self.assertRaises(Unsupported):
                    block_sparse_attention(
                        *args, indices(ptr), indices([0] + cols[1:]), 64
                    )

    def test_opt_in_and_fallbacks(self):
        q = self.draw(1, 8, 256, 64).to("mps")
        with session("mps") as counts:
            self.assertTrue(torch.equal(checked(q, q, q), sdpa(q, q, q)))
            self.assertEqual(counts["attention/tiled"], 0)
            with patch.dict(os.environ, METALPORT_TILED_ATTENTION="1"):
                self.close(checked(q, q, q), sdpa(*([q.cpu().double()] * 3)))
                self.assertEqual(counts["attention/tiled"], 1)
            with patch.dict(os.environ, METALPORT_TILED_ATTENTION="0"):
                self.assertTrue(
                    torch.equal(
                        checked(q, q, q, is_causal=True), sdpa(q, q, q, is_causal=True)
                    )
                )
            self.assertIsNone(tiled.tiled(q, q, q, mask=q))
            self.assertIsNone(tiled.tiled(q, q, q, csr=([0, 1], [100], 256)))
            self.assertIsNone(tiled.tiled(q, q, q, scale=float("nan")))
            self.assertIsNone(tiled.tiled(q, q, q[..., 1:]))
            self.assertEqual(counts["attention/tiled"], 1)

    def test_causal_and_compiled(self):
        from metalport.compiler.hf_backend import _run

        with session("mps") as counts:
            q = self.draw(1, 4, 256, 64).to("mps")
            k, v = [self.draw(1, 2, 256, 64).to("mps") for _ in range(2)]
            ref = sdpa(
                *(x.cpu().double() for x in (q, k, v)), is_causal=True, enable_gqa=True
            )
            self.close(checked(q, k, v, is_causal=True, enable_gqa=True), ref)
            self.close(_run(q, k, v, None, None, True), ref)
            self.assertEqual(counts["compiler/tiled_prefill"], 1)
            self.assertEqual(counts["attention/tiled"], 2)
            checked(q[:, :, :128], k, v, is_causal=True, enable_gqa=True)
            self.assertEqual(counts["attention/tiled"], 2)

    def test_rotary_cache(self):
        with session("mps") as counts:
            for dtype in (torch.float16, torch.float32):
                for old, h, g, d in (
                    (1023, 8, 2, 64),
                    (1031, 14, 2, 64),
                    (4133, 14, 2, 64),
                    (4096, 16, 2, 128),
                ):
                    q, k, v, kc, vc = [
                        self.draw(1, length, heads, d, dt=dtype).to("mps")
                        for length, heads in (
                            (1, h),
                            (1, g),
                            (1, g),
                            (old + 3, g),
                            (old + 3, g),
                        )
                    ]
                    cos, sin = [self.draw(old + 1, d // 2).to("mps") for _ in range(2)]
                    for inter in [True, False]:
                        previous_calls = counts["attention/rotary_append"]
                        refk, refv = kc.clone(), vc.clone()
                        with patch.dict(os.environ, METALPORT_TILED_ATTENTION="0"):
                            ref = flash_attn_with_kvcache(
                                q,
                                refk,
                                refv,
                                k,
                                v,
                                cos,
                                sin,
                                old,
                                rotary_interleaved=inter,
                            )
                        kc[:, old].fill_(torch.nan)
                        vc[:, old].fill_(torch.nan)
                        out = flash_attn_with_kvcache(
                            q, kc, vc, k, v, cos, sin, old, rotary_interleaved=inter
                        )
                        self.assertTrue(torch.equal(kc, refk) and torch.equal(vc, refv))
                        self.assertTrue(torch.equal(out, ref))
                        self.assertEqual(
                            counts["attention/rotary_append"] - previous_calls,
                            int(old != 1031),
                        )
                        with self.assertRaises(Unsupported):
                            flash_attn_with_kvcache(
                                q, kc, vc, k, v, cos[:old], sin[:old], old
                            )
                        self.assertTrue(torch.equal(kc, refk) and torch.equal(vc, refv))
            self.assertEqual(counts["attention/rotary_append"], 12)
