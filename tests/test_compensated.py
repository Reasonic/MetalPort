import unittest

import torch
from torch.nn.functional import rms_norm

from benchmarks.field.compensated import CompensatedRMS, _energy


@unittest.skipUnless(torch.backends.mps.is_available(), "MPS required")
class CompensatedTests(unittest.TestCase):
    @torch.inference_mode()
    def test_energy_and_strides(self):
        gen = torch.Generator().manual_seed(259)
        for n in (32, 127, 384, 512, 7168):
            storage = torch.randn(17, n + 7, generator=gen)
            storage[:, 5] *= 4096
            x = storage[:, 2:2+n]
            weight = torch.randn(n, generator=gen)
            ref = x.square().double().sum(-1, keepdim=True).float()
            got = _energy(x.contiguous().to("mps")).cpu()
            torch.testing.assert_close(got, ref, rtol=0, atol=0)
            with CompensatedRMS():
                out = rms_norm(storage.to("mps")[:, 2:2+n], (n,), weight.to("mps"), 1e-6)
            torch.testing.assert_close(out.cpu(), x * torch.rsqrt(ref/n + 1e-6) * weight,
                                       atol=1e-6, rtol=1e-6)

    def test_other_dispatch(self):
        x = torch.randn(2, 32, requires_grad=True)
        w = torch.randn(32)
        y = rms_norm(x, (32,), w, 1e-6)
        with CompensatedRMS():
            actual = rms_norm(x, (32,), w, 1e-6)
        self.assertTrue(torch.equal(y, actual))
        actual.sum().backward()
        self.assertTrue(torch.isfinite(x.grad).all())
