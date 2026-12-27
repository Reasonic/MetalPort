"""Packed Q4 layout and dispatch checks. MPS execution is explicitly opt-in."""

import os
import struct
import unittest

import torch
from torch.nn import functional as F

from metalport.affine_q4 import AffineQ4Expert, AffineQ4Linear, _grid, _storage
from metalport.runtime import Unsupported


def fixture(rows, k, seed=81):
    # All 16 code values, including the sign bit of the final packed nibble.
    rng = torch.Generator().manual_seed(seed)
    codes = torch.randint(0, 16, (rows, k), generator=rng)
    codes[0, :16] = torch.arange(16)
    shifts = torch.arange(8) * 4
    weight = (codes.view(rows, k // 8, 8) << shifts).sum(-1).to(torch.uint32)
    shape = (rows, k // 64)
    scales = (torch.randint(-8, 9, shape, generator=rng) / 128).bfloat16()
    biases = (torch.randint(-31, 32, shape, generator=rng) / 64).bfloat16()
    dense = codes.float() * scales.float().repeat_interleave(
        64, 1
    ) + biases.float().repeat_interleave(64, 1)
    return (weight, scales, biases), dense


def emulate(x, packed, reuse, compact=False):
    """Model the lane layout with exact dyadic test inputs on CPU."""
    weight, scales, biases = _storage(*packed)
    rows, words = weight.shape
    nr, nt, threads = _grid(len(x), rows, reuse, compact)
    row_tiles = (rows + nr - 1) // nr
    result = torch.empty((len(x), rows))
    seen = set()

    def coeff(bits):
        return struct.unpack("<f", struct.pack("<I", (bits & 65535) << 16))[0]

    w, s, b = (buf.reshape(-1).tolist() for buf in (weight, scales, biases))
    inputs = x.tolist()
    for group in range(threads // 32):
        batch = (group // row_tiles) * nt
        first = (group % row_tiles) * nr
        for r in range(nr):
            row = min(first + r, rows - 1)
            for t in range(nt):
                token = min(batch + t, len(x) - 1)
                sums = []
                for lane in range(32):
                    partial = [0.0] * 4
                    for j in range(lane, words, 32):
                        index = row * words + j
                        a = coeff(s[index // 8])
                        bias = coeff(b[index // 8])
                        for i in range(8):
                            q = (w[index] >> (4 * i)) & 15
                            partial[i % 4] += (q * a + bias) * inputs[token][j * 8 + i]
                    sums.append((partial[0] + partial[1]) + (partial[2] + partial[3]))
                if first + r < rows and batch + t < len(x):
                    assert (token, row) not in seen
                    seen.add((token, row))
                    result[token, row] = sum(sums)
    assert len(seen) == result.numel()
    return result


class AffineQ4Test(unittest.TestCase):
    def test_compact_layout(self):
        packed, dense = fixture(5, 320)
        for n, nt in enumerate((1, 2, 3, 4, 3, 3, 4, 4, 3, 4), 1):
            self.assertEqual(_grid(n, 5, True, True)[:2], (2, nt))
            self.assertEqual(_grid(n, 5, False, True), _grid(n, 5, False))
            x = (torch.arange(n * 320).reshape(n, 320) % 11 - 5).float() / 8
            self.assertTrue(torch.equal(emulate(x, packed, True, True), x @ dense.T))
        with self.assertRaises(Unsupported):
            _grid(0, 3, True, True)
        with self.assertRaises(Unsupported):
            AffineQ4Linear(*packed, compact=1)

    def test_storage_keeps_checkpoint_bits(self):
        packed, _ = fixture(5, 192)
        views = _storage(*packed)
        self.assertEqual(views[0][0, 0].item(), 0x76543210)
        self.assertEqual(views[0][0, 1].item() & 0xFFFFFFFF, 0xFEDCBA98)
        for original, view in zip(packed, views):
            self.assertEqual(original.data_ptr(), view.data_ptr())
            self.assertTrue(
                torch.equal(original.view(torch.uint8), view.view(torch.uint8))
            )

    def test_lane_order_group_boundaries_and_tails(self):
        for rows, tokens, k in (
            (1, 1, 64),
            (3, 2, 128),
            (4, 4, 256),
            (5, 7, 320),
            (2, 9, 512),
        ):
            packed, dense = fixture(rows, k)
            x = (torch.arange(tokens * k).reshape(tokens, k) % 11 - 5).float() / 8
            ref = x @ dense.T
            single = emulate(x, packed, False)
            tiled = emulate(x, packed, True)
            self.assertTrue(torch.equal(single, ref))
            self.assertTrue(
                torch.equal(single.view(torch.int32), tiled.view(torch.int32))
            )

    def test_grid_and_rejections(self):
        self.assertEqual(_grid(1, 5, True), (1, 1, 160))
        self.assertEqual(_grid(5, 5, True), (2, 4, 192))
        self.assertEqual(_grid(5, 5, False), (1, 1, 800))
        for args in ((0, 1, True), (1, 1, 1), (2**26, 1, False)):
            with self.assertRaises(Unsupported):
                _grid(*args)
        (w, s, b), _ = fixture(4, 128)
        for packed in (
            (w.int(), s, b),
            (w, s.float(), b),
            (w, s, b.float()),
            (w[:, :9].contiguous(), s, b),
            (w, s[:1], b),
            (w, s, b.T),
            (w, s, b * float("nan")),
            (w, s * float("inf"), b),
            (w, s, b.clone().requires_grad_()),
        ):
            with self.assertRaises(Unsupported):
                _storage(*packed)
        with self.assertRaises(Unsupported):
            AffineQ4Linear(w, s, b, "cpu")

    def test_expert_routes_reuse_to_all_three_projections(self):
        class Stub(AffineQ4Linear):
            def __init__(self, w):
                self.device = w.device
                self.out_features, self.in_features = w.shape
                self.w = w
                self.calls = []

            def __call__(self, x, *, reuse=False):
                self.calls.append(reuse)
                return x @ self.w.T

        gate, up, down = [Stub(fixture(4, 64, i)[1]) for i in range(3)]
        with self.assertRaises(Unsupported):
            AffineQ4Expert(gate, up, down)
        down = Stub(down.w.T)
        expert = AffineQ4Expert(gate, up, down)
        x = torch.ones((5, 64))
        ref = (F.silu(x @ gate.w.T) * (x @ up.w.T)) @ down.w.T
        for reuse in (False, True):
            self.assertTrue(torch.equal(expert(x, reuse=reuse), ref))
        for proj in (gate, up, down):
            self.assertEqual(proj.calls, [False, True])
        expert(x[:2], reuse=True)
        for proj in (gate, up, down):
            self.assertFalse(proj.calls[-1])
        with self.assertRaises(Unsupported):
            expert(x[:2], reuse=1)

    @unittest.skipUnless(os.getenv("METALPORT_TEST_Q4_MPS") == "1", "Opt-in MPS check")
    @torch.inference_mode()
    def test_compact_full_and_partial_tiles(self):
        for rows, k in ((1, 64), (6, 192), (17, 256), (96, 768), (128, 1536)):
            packed, _ = fixture(rows, k)
            op = AffineQ4Linear(*packed, compact=True)
            gen = torch.Generator().manual_seed(rows)
            for n in (*range(1, 14), 31, 32, 127, 128):
                x = torch.randn(n, k + 1, generator=gen).to("mps")[:, 1:]
                self.assertTrue(
                    torch.equal(
                        op(x).cpu().view(torch.int32),
                        op(x, reuse=True).cpu().view(torch.int32),
                    ),
                    (rows, k, n),
                )

    @unittest.skipUnless(os.getenv("METALPORT_TEST_Q4_MPS") == "1", "Opt-in MPS check")
    @torch.inference_mode()
    def test_mps_parity(self):
        def make(rows, k, seed):
            packed, ref = fixture(rows, k, seed)
            layer = AffineQ4Linear(*packed)
            self.assertEqual(layer.nbytes, sum(t.nbytes for t in packed))
            return layer, ref

        gate, g = make(128, 320, 1)
        up, u = make(128, 320, 2)
        down, d = make(65, 128, 3)
        expert = AffineQ4Expert(gate, up, down)
        odd, o = make(65, 320, 4)
        for count in (1, 2, 3, 4, 5, 6, 8, 9, 17):
            cpu = (torch.arange(count * 321).reshape(count, 321) % 11 - 5).float() / 16
            x = cpu.to("mps")[:, 1:]
            cpu = cpu[:, 1:]
            for op, ref in (
                (odd, cpu @ o.T),
                (expert, (F.silu(cpu @ g.T) * (cpu @ u.T)) @ d.T),
            ):
                direct = op(x).cpu()
                reused = op(x, reuse=True).cpu()
                self.assertTrue(
                    torch.equal(direct.view(torch.int32), reused.view(torch.int32))
                )
                torch.testing.assert_close(direct, ref, rtol=2e-5, atol=1e-5)
            for layer in (odd, gate, up, down):
                layer.compact = True
            for op in (odd, expert):
                self.assertTrue(
                    torch.equal(
                        op(x).cpu().view(torch.int32),
                        op(x, reuse=True).cpu().view(torch.int32),
                    )
                )
            for layer in (odd, gate, up, down):
                layer.compact = False
