"""Cross-backend coverage for capture, compiled math and resident arrays."""

from pathlib import Path
import importlib.util
import tempfile
import unittest

import numpy as np
import torch
from torch.nn import functional as F

from benchmarks.field import portfolio
from metalport import cupy_ops as cp
from metalport.compiler import compile_attention, use_compiler
from metalport.compat import transform
from metalport.graph import _REVISIONS, capture_with_backend
from metalport.runtime import Unsupported, session

MPS = torch.backends.mps.is_available()


class Arrays(unittest.TestCase):
    def test_script(self):
        with tempfile.TemporaryDirectory() as root, use_compiler(), session("cpu"):
            p = Path(root) / "model.py"
            p.write_text("""import cupy as xp
x = xp.arange(12, dtype=xp.float32).reshape(3, 4)
y = xp.stack([x, x], axis=1)
s = xp.squeeze(xp.expand_dims(y, -1), -1)
z = xp.matmul(s, xp.swapaxes(s, -1, -2))
w = xp.moveaxis(z, 0, -1)
t = xp.repeat(xp.tile(xp.ravel(w), 2), 2)
a = xp.cumsum(t)
ix = xp.argmax(a)
iy = xp.argmin(a)
b = xp.broadcast_to(x, (2, 3, 4))
""")
            scope = {}
            exec(transform(p, package_root=Path(root))[0], scope)
            self.assertIs(scope["xp"], cp)
            self.assertEqual(scope["z"].shape, (3, 2, 2))
            self.assertEqual(scope["b"].shape, (2, 3, 4))
            for key in ("a", "ix", "iy"):
                self.assertIsInstance(scope[key], cp.ndarray)
            ref = np.arange(12, dtype=np.float32).reshape(3, 4)
            np.testing.assert_array_equal(
                (scope["x"] @ scope["x"].T).get(), ref @ ref.T
            )
            np.testing.assert_array_equal(scope["x"].cumsum().get(), ref.cumsum())

    def test_guards(self):
        with use_compiler(), session("cpu"):
            x = cp.ones((3, 1, 4), dtype=cp.float32)
            for f in (
                lambda: cp.moveaxis(x, (1, 1), (0, 2)),
                lambda: cp.squeeze(x, 0),
                lambda: cp.swapaxes(x, 3, 0),
                lambda: cp.ravel(x, order="F"),
                lambda: cp.stack([x, x.astype(cp.float16)]),
                lambda: cp.repeat(x, -1),
                lambda: cp.tile(x, 2**31),
                lambda: cp.broadcast_to(x, (1, 1, 4)),
                lambda: cp.argmax(x, out=x),
                lambda: cp.cumsum(x, dtype=np.float64),
                lambda: cp.matmul(x, x.astype(cp.float16)),
            ):
                with self.assertRaises(Unsupported):
                    f()

    @unittest.skipUnless(MPS, "needs MPS")
    def test_resident(self):
        for name in portfolio.ARRAYS:
            with self.subTest(name=name):
                portfolio.array(name)


@unittest.skipUnless(
    MPS and torch.version.git_version in _REVISIONS, "requires tested graph build"
)
class Graph(unittest.TestCase):
    def test_ops(self):
        for name in portfolio.GRAPH:
            with self.subTest(name=name):
                portfolio.graph(name)

    @torch.inference_mode()
    def test_state(self):
        x = torch.randn(2, 4, 8, 12, device="mps")
        ref = x.clone()
        mean = torch.zeros(4, device="mps")
        var = torch.ones_like(mean)
        for fn in (
            lambda a: a.relu_(),
            lambda a: F.batch_norm(a, mean, var, training=True),
            lambda a: F.dropout(a, 0.25, training=True),
            lambda a: F.dropout(a, 0.25, training=True, inplace=True),
        ):
            with self.assertRaises(Unsupported):
                capture_with_backend("aten", fn, x)
        self.assertTrue(torch.equal(x, ref))
        self.assertTrue(torch.equal(mean, torch.zeros_like(mean)))
        self.assertTrue(torch.equal(var, torch.ones_like(var)))

        def run(a):
            y = F.batch_norm(a, mean, var, training=False)
            return F.max_pool2d(
                F.dropout(y.relu_(), 0.2, training=False, inplace=True), 2
            )

        g, y = capture_with_backend("aten", run, x)
        for value in (0.0, 1.0, -1.0):
            mean.fill_(value)
            x.normal_()
            g.replay()
            self.assertTrue(torch.equal(y, run(x)))


class Compiled(unittest.TestCase):
    def test_unsupported_activations(self):
        with self.assertRaises(Unsupported):
            compile_attention(lambda s, b, h, i, j: F.elu(s, inplace=True))
        with self.assertRaises(Unsupported):
            compile_attention(
                lambda s, b, h, i, j: F.leaky_relu(s, negative_slope=float("nan"))
            )

    @unittest.skipUnless(MPS, "needs MPS")
    def test_scores(self):
        for name in portfolio.SCORES:
            with self.subTest(name=name):
                torch.manual_seed(175)
                portfolio.score(name)

    @unittest.skipUnless(
        MPS and importlib.util.find_spec("llvmlite"), "needs MPS compiler"
    )
    def test_assembly_and_cuda(self):
        for name in (*portfolio.CUDA, *portfolio.PTX):
            with self.subTest(name=name):
                portfolio.kernel(name)
