"""Independent references for the dense inference rotary module."""

import unittest

import torch

from metalport.flash_rotary import RotaryEmbedding
from metalport.runtime import Unsupported


class FlashRotary(unittest.TestCase):
    @torch.inference_mode()
    def test_41_rotary_pair(self):
        # Complex FP64 CPU reference with unchanged final half of every head.
        for device in ["cpu", "mps"] if torch.backends.mps.is_available() else ["cpu"]:
            for interleaved in (False, True):
                gen = torch.Generator().manual_seed(4870)
                x = torch.randn(2, 5, 3, 4, 64, generator=gen)
                positions = torch.arange(7, 12, dtype=torch.float64)
                frequency = 10000.0 ** (-torch.arange(16, dtype=torch.float64) / 16)
                angles = positions[:, None] * frequency
                phase = torch.polar(torch.ones_like(angles), angles)[
                    None, :, None, None
                ]
                heads = x[:, :, :2, :, :32].double()
                pair = (
                    heads.unflatten(-1, (16, 2))
                    if interleaved
                    else torch.stack(heads.chunk(2, -1), -1)
                )
                result = torch.view_as_real(torch.view_as_complex(pair) * phase)
                expected = x.clone()
                expected[:, :, :2, :, :32] = (
                    result.flatten(-2)
                    if interleaved
                    else result.transpose(-1, -2).flatten(-2)
                )
                rope = RotaryEmbedding(32, interleaved=interleaved)
                actual = x.clone().to(device)
                self.assertIs(rope(actual, seqlen_offset=7, max_seqlen=12), actual)
                torch.testing.assert_close(actual.cpu(), expected, atol=3e-6, rtol=3e-6)

    @torch.inference_mode()
    def test_42_shared_planes(self):
        packed = torch.randn(1, 1, 3 * 4 * 64)
        q, kv = packed.split((256, 512), -1)
        q = q.reshape(1, 1, 4, 64)
        kv = kv.reshape(1, 1, 2, 4, 64)
        original = kv[:, :, 1].clone()
        rope = RotaryEmbedding(32)
        rope(q, kv, seqlen_offset=3)
        self.assertTrue(torch.equal(kv[:, :, 1], original))
        before = packed.clone()
        with self.assertRaises(Unsupported):
            rope(kv[:, :, 0], kv, seqlen_offset=2)
        self.assertTrue(torch.equal(packed, before))

    @torch.inference_mode()
    def test_43_cache_growth(self):
        r = RotaryEmbedding(16, base=1000)
        x = torch.randn(1, 3, 3, 1, 16)
        r(x, max_seqlen=5)
        first = r._cos_cached
        r(x, max_seqlen=4)
        self.assertIs(r._cos_cached, first)
        r(x.half(), max_seqlen=8)
        self.assertEqual(r._cos_cached.shape, (8, 8))
        self.assertTrue(torch.equal(r._cos_cached[:5], first.half()))
        old = x.clone()
        with self.assertRaises(Unsupported):
            r(x, seqlen_offset=2, max_seqlen=4)
        self.assertTrue(torch.equal(old, x))

    @torch.inference_mode()
    def test_44_offset_decode(self):
        gen = torch.Generator().manual_seed(2941)
        q = torch.randn(1, 7, 8, 64, generator=gen)
        kv = torch.randn(1, 7, 2, 2, 64, generator=gen)
        r = RotaryEmbedding(48)
        a, b = r(q.clone(), kv.clone())
        for i in range(7):
            r(q[:, i : i + 1], kv[:, i : i + 1], seqlen_offset=i)
        self.assertTrue(torch.equal(a, q))
        self.assertTrue(torch.equal(b, kv))


class PrefillHistory(unittest.TestCase):
    @torch.inference_mode()
    def test_history_window(self):
        from metalport.causal_conv import raw_prefill_history

        mod = torch.nn.Identity().eval()
        for n in (1, 5):
            data = torch.arange(n * 6.0).view(2, n, 3)
            dest = torch.full((2, 3, 3), -1.0)
            with raw_prefill_history([(mod, 3, lambda: dest)]):
                out = mod(data.clone())
                out.zero_()
            expected = torch.zeros_like(dest)
            expected[:, :, -min(3, n) :] = data[:, -3:].transpose(1, 2)
            self.assertTrue(torch.equal(expected, dest))
            self.assertFalse(mod._forward_hooks)

    @torch.inference_mode()
    def test_history_failure_is_atomic(self):
        from metalport.causal_conv import raw_prefill_history

        a, b = [torch.nn.Identity().eval() for _ in range(2)]
        dest = torch.full((2, 3, 4), -1.0)
        x = torch.zeros((2, 1, 3))
        for bad in (
            dest,
            None,
            dest[:, :, :1],
            dest.double(),
            dest[:1].expand_as(dest),
        ):
            with self.assertRaises(Unsupported):
                with raw_prefill_history([(a, 4, lambda: dest), (b, 4, lambda: bad)]):
                    a(x)
                    b(x)
            self.assertTrue((dest == -1).all())
            self.assertFalse(a._forward_hooks or b._forward_hooks)
        for count in (0, 2):
            with self.assertRaises(Unsupported):
                with raw_prefill_history([(a, 4, lambda: dest)]):
                    for _ in range(count):
                        a(x)
            self.assertFalse(a._forward_hooks)
            self.assertTrue((dest == -1).all())
