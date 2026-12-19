"""Check packed state extraction and independent Metal sequence bounds."""

import unittest

import torch
from torch.nn import functional as F

from metalport.causal_conv import causal_conv1d_varlen_states as histories
from metalport.ssd import mamba_chunk_scan_combined as scan
from metalport.runtime import Unsupported, session


class PackedScan(unittest.TestCase):
    device = "cpu"

    def tensor(self, x):
        return torch.tensor(x, dtype=torch.int32, device=self.device)

    def setUp(self):
        torch.manual_seed(45004)
        self.offsets = self.tensor([0, 1, 6, 8])
        self.ids = self.tensor([[1, 3, 3, 3, 3, 3, 8, 8]])

    @torch.inference_mode()
    def test_history(self):
        x = torch.randn(8, 9, device=self.device)
        for n in (1, 4, 11):
            actual = histories(x, self.offsets, n)
            expected = torch.stack(
                [
                    F.pad(t.T, (max(0, n - len(t)), 0))[:, -n:]
                    for t in x.split([1, 5, 2])
                ]
            )
            torch.testing.assert_close(actual, expected, rtol=0, atol=0)

    @torch.inference_mode()
    def test_packed(self):
        for width in (1, 31, 32, 33, 128, 256):
            x = torch.randn(1, 8, 6, 3, device=self.device)
            dt = torch.randn(1, 8, 6, device=self.device)
            a = -torch.rand(6, device=self.device)
            coeff = torch.randn(1, 8, 2, width, device=self.device)
            c = torch.randn_like(coeff)
            gate = torch.randn_like(x)
            skip = torch.randn(6, device=self.device)
            kwargs = dict(D=skip, dt_softplus=True, return_final_states=True)
            with session(self.device) as counts:
                out, last, states = scan(
                    x,
                    dt,
                    a,
                    coeff,
                    c,
                    4,
                    z=gate,
                    seq_idx=self.ids,
                    cu_seqlens=self.offsets,
                    return_varlen_states=True,
                    **kwargs,
                )
                self.assertEqual(counts["grouped_scan/packed"], 1)
                if self.device == "mps":
                    self.assertEqual(counts["grouped_scan/metal"], 1)
                splits = []
                for lo, hi in [(0, 1), (1, 6), (6, 8)]:
                    splits.append(
                        scan(
                            x[:, lo:hi],
                            dt[:, lo:hi],
                            a,
                            coeff[:, lo:hi],
                            c[:, lo:hi],
                            4,
                            z=gate[:, lo:hi],
                            **kwargs,
                        )
                    )
                torch.testing.assert_close(
                    out, torch.cat([s[0] for s in splits], dim=1)
                )
                torch.testing.assert_close(
                    states, torch.cat([s[1] for s in splits], dim=0)
                )
                torch.testing.assert_close(last, splits[-1][1])
                last.zero_()
                torch.testing.assert_close(states[-1:], splits[-1][1])

    @torch.inference_mode()
    def test_bad_boundaries(self):
        x = torch.randn(1, 8, 2, 4, device=self.device)
        dt = torch.randn(1, 8, 2, device=self.device)
        a = -torch.rand(2, device=self.device)
        with session(self.device) as counts:
            for offsets, labels in [
                (v, self.ids)
                for v in (
                    self.tensor([0, 1, 5, 8]),
                    self.tensor([0, 1, 1, 8]),
                    self.tensor([1, 6, 8]),
                    self.tensor([0, 6, 9]),
                    self.tensor([0, 1, 7]),
                    self.offsets.long(),
                )
            ] + [
                (self.offsets, None),
                (self.offsets, -self.ids),
                (self.offsets, self.ids % 7),
            ]:
                with self.assertRaises(Unsupported):
                    scan(
                        x,
                        dt,
                        a,
                        x,
                        x,
                        8,
                        seq_idx=labels,
                        cu_seqlens=offsets,
                        return_varlen_states=True,
                    )
            self.assertEqual(counts["grouped_scan/packed"], 0)
            for offsets in ([0, 9], [1, 8], [0, 3, 2, 8]):
                with self.assertRaises(Unsupported):
                    histories(x[0, :, 0], self.tensor(offsets), 3)


@unittest.skipUnless(torch.backends.mps.is_available(), "requires MPS")
class PackedScanMPS(PackedScan):
    device = "mps"
