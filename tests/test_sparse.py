import unittest

import numpy as np
import torch
import torch.nn.functional as F

from align_clouds import estimate, mutual
from fcgf import voxelize
from metalport.audit import inspect_source
from metalport.runtime import session, Unsupported
from metalport.sparse import (downsample, fold_batch_norm, neighborhood,
                              sparse_conv3d, unique_rows)


class Sparse(unittest.TestCase):
    def test_review(self):
        for code in ("import MinkowskiEngine as ME", "from warpconvnet.models.fcgf import ResUNetBN2C"):
            rows, patch = inspect_source(code)
            self.assertEqual(patch, code)
            self.assertIn("metalport.sparse", rows[0]["action"])

    def test_voxels(self):
        p = np.array([[0., 0., 0.], [-.00001, 0., 0.], [.024, .024, 0.]])
        grid, keep = voxelize(p)
        self.assertEqual(keep.tolist(), [1, 0])
        self.assertEqual(grid.tolist(), [[-1, 0, 0], [0, 0, 0]])
        with self.assertRaises(ValueError):
            voxelize(np.array([[np.nan, 0, 0]]))

    def test_contracts(self):
        xyz = [[0, 0, 0]]
        for rows in (xyz*2, [], [[0., 0., 0.]], [[0, 0, 2**31]]):
            with self.assertRaises(ValueError):
                neighborhood(rows)
        with self.assertRaises(ValueError):
            neighborhood(xyz, targets=xyz*2)
        with self.assertRaises(Unsupported):
            neighborhood(xyz, 2)
        with self.assertRaises(Unsupported):
            sparse_conv3d(torch.ones(1, 1), neighborhood(xyz), torch.ones(27, 2, 2))

    def test_large_span(self):
        coords = np.array([[-2**31]*3, [2**31-1]*3, [2**31-2, 2**31-1, 2**31-1]])
        self.assertEqual(len(unique_rows(coords)[0]), 3)
        m = neighborhood(coords).indices
        self.assertEqual(m[:, 13].tolist(), [0, 1, 2])
        self.assertEqual(m[:, 14].tolist(), [3, 3, 1])
        self.assertEqual(m[:, 12].tolist(), [3, 2, 3])

    def test_fold(self):
        w, x = torch.randn(3, 5), torch.randn(4, 3)
        b, gamma, beta, mu, var = torch.randn(5, 5)
        a, bias = fold_batch_norm(w, gamma, beta, mu, var.abs()+1, b)
        torch.testing.assert_close(x@a + bias, F.batch_norm(x@w+b, mu, var.abs()+1, gamma, beta))

    def check_against_dense(self, device):
        # A shifted, even-sided box keeps the stride-2 origin at an even coordinate.
        coords = np.argwhere(np.random.default_rng(7).random((2, 8, 8, 8)) < .14)
        coords[:, 1:] -= 4
        generator = torch.Generator().manual_seed(41)
        with session(device) as calls:
            for stride, dilation, cin in [(1, 2, 3), (2, 1, 4)]:
                coarse = downsample(coords, stride)
                plan = neighborhood(coords, stride=stride, targets=coarse,
                                    dilation=dilation, device=device)
                self.assertTrue(torch.equal(plan.indices.cpu(), neighborhood(
                    coords, stride=stride, targets=coarse, dilation=dilation).indices))
                b, x, y, z = coords.T
                i, u, v, w = coarse.T
                p = (b, slice(None), z+4, y+4, x+4)
                q = (i, slice(None), w+4//stride, v+4//stride, u+4//stride)
                features = torch.randn(len(coords)+1, cin, generator=generator)
                kernel = torch.randn(27, cin, 5, generator=generator)*.1
                bias = torch.randn(5, generator=generator)
                volume = torch.zeros(2, cin, 8, 8, 8)
                volume[p] = features[1:]
                dense = kernel.reshape(3, 3, 3, cin, 5).permute(4, 3, 0, 1, 2)
                ref = F.conv3d(volume, dense, bias, stride=stride, dilation=dilation, padding=dilation)
                out = sparse_conv3d(features.to(device)[1:], plan, kernel.to(device), bias.to(device),
                                    workspace=27*cin*4*17)
                torch.testing.assert_close(out.cpu(), ref[q], atol=2e-5, rtol=1e-5)
                back = torch.randn(len(coarse), 5, generator=generator)
                volume = torch.zeros_like(ref)
                volume[q] = back
                ref = F.conv_transpose3d(volume, dense, stride=stride, padding=dilation,
                                         dilation=dilation, output_padding=stride-1)
                out = sparse_conv3d(back.to(device), plan.reverse(), kernel.transpose(1, 2).to(device))
                torch.testing.assert_close(out.cpu(), ref[p], atol=2e-5, rtol=1e-5)
            self.assertEqual(sum(calls.values()), 4)

    def test_cpu_dense(self):
        self.check_against_dense("cpu")

    @unittest.skipUnless(torch.backends.mps.is_available(), "Needs MPS")
    def test_metal_dense(self):
        self.check_against_dense("mps")

    def test_rigid_fit(self):
        rng = np.random.default_rng(4)
        src = rng.normal(size=(100, 3))
        dst = src[:, [1, 0, 2]] * [-1., 1., 1.] + [1., 2., -1.]
        dst[:40] = rng.normal(size=(40, 3))
        result = estimate(src, dst)
        self.assertEqual(result["inliers"], 60)
        expected = [[0,-1,0,1], [1,0,0,2], [0,0,1,-1], [0,0,0,1]]
        np.testing.assert_allclose(result["transform"], expected, atol=1e-10)
        a = np.eye(4, dtype=np.float32)
        i, j = mutual(a, a[[3, 0, 2]], "cpu")
        self.assertEqual(list(zip(i, j)), [(0, 1), (2, 2), (3, 0)])
        with self.assertRaises(ValueError):
            estimate(np.ones_like(src), np.ones_like(dst))

    def test_matching_cpu(self):
        from metalport.matching import nearest
        with session("cpu"):
            gen = torch.Generator().manual_seed(97)
            for h, w in [(1, 1), (172, 67), (64, 32), (66, 1)]:
                a, b = (torch.randint(-3, 3, (n, 11), generator=gen).float() for n in (h, w))
                a[-1], b[-1] = a[0].clone(), b[0].clone()
                f, r = nearest(a, b, workspace=4*w*65)
                ref = a @ b.T
                self.assertTrue(torch.equal(f, ref.argmax(1)))
                self.assertTrue(torch.equal(r, ref.argmax(0)))

    @unittest.skipUnless(torch.backends.mps.is_available(), "Needs MPS")
    def test_matching(self):
        from metalport.matching import nearest
        with session("mps"):
            gen = torch.Generator().manual_seed(97)
            for h, w in [(1, 1), (172, 67), (64, 32), (66, 1)]:
                a, b = (torch.randint(-3, 3, (n, 11), generator=gen).float() for n in (h, w))
                a[-1], b[-1] = a[0].clone(), b[0].clone()
                f, r = nearest(a.to("mps"), b.to("mps"), workspace=4*w*65)
                ref = a @ b.T
                self.assertTrue(torch.equal(f.cpu(), ref.argmax(1)))
                self.assertTrue(torch.equal(r.cpu(), ref.argmax(0)))
            one = torch.zeros((1, 1), device="mps")
            many = one.expand(2**26, 1)
            with self.assertRaises(Unsupported):
                nearest(one, many, workspace=4*len(many))
            with self.assertRaises(Unsupported):
                nearest(many, one, workspace=4*len(many))
