"""Regression and rejection tests from the three-way compatibility review."""

import ast
import importlib.util
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

import numpy as np
import torch

from metalport import cupy_ops as cp
from metalport.compat import transform
from metalport.compiler import use_compiler
from metalport.compiler.jit import _constant
from metalport.graph import capture_with_backend
from metalport.runtime import session, Unsupported


class Literals(unittest.TestCase):
    def test_conditional(self):
        for source, expected in (
            ("7 if not False and 3 < 4 <= 8 else 5", 7),
            ("(~7) & 255 if 4 != 5 or False else 0", 248),
            ("-1 if 7 > 4 == 3 else 2", 2),
        ):
            self.assertEqual(_constant(ast.parse(source, mode="eval").body), expected)

    def test_no_short_circuit_escape(self):
        for source in (
            "4 if True else foo()",
            "True or secret",
            "False and 1 / 0",
            "3 if 1 else 2",
            "True and 3",
            "0 > 1 > bad()",
            "~3.0",
            "not 5",
            "0 is 0",
            "1 if False else 1e999",
        ):
            with self.subTest(source=source), self.assertRaises(Unsupported):
                _constant(ast.parse(source, mode="eval").body)


class MaskTests(unittest.TestCase):
    def check_masks(self, device):
        with session(device), use_compiler():
            data = np.array([-128, 0, 1, 99], dtype=np.int32)
            a = cp.asarray(data)
            for m, ref in (
                (a == 0, data == 0),
                (a != 1, data != 1),
                (a > -2, data > -2),
                (1 >= a, 1 >= data),
                ((a > 1) == (a < 3), (data > 1) == (data < 3)),
            ):
                self.assertEqual(m.device.type, device)
                np.testing.assert_array_equal(cp.asnumpy(m), ref)
            for op in (
                lambda: a > 0.5,
                lambda: a == 2**40,
                lambda: a == a.astype(np.float32),
                lambda: bool(a > 1),
                lambda: cp.logical_not(a),
                lambda: cp.logical_or(a, a > 1),
                lambda: cp.isnan(a),
            ):
                with self.assertRaises(Unsupported):
                    op()

    def test_cpu(self):
        self.check_masks("cpu")

    @unittest.skipUnless(torch.backends.mps.is_available(), "requires MPS")
    def test_metal(self):
        self.check_masks("mps")

    def test_import(self):
        with TemporaryDirectory() as tmp, session("cpu"), use_compiler():
            path = Path(tmp) / "example.py"
            path.write_text("""import cupy as cp
def clean(data):
    x = cp.asarray(data)
    return cp.where(cp.logical_and(cp.isfinite(x), x >= 1.0), x, 0.0)
""")
            scope = {}
            exec(transform(path)[0], scope)
            y = scope["clean"](np.array([np.nan, -1, 1, 3, np.inf], dtype=np.float32))
            np.testing.assert_array_equal(cp.asnumpy(y), [0, 0, 1, 3, 0])


@unittest.skipUnless(torch.backends.mps.is_available(), "requires MPS")
class PairedReplay(unittest.TestCase):
    @torch.inference_mode()
    def test_topk_bound_is_source_extent(self):
        scores = torch.randn(2, 13, device="mps")

        def step(table):
            ids = scores.topk(2).indices
            return table.gather(1, ids)

        with self.assertRaisesRegex(Unsupported, "index bounds"):
            capture_with_backend("aten", step, torch.ones(2, 2, device="mps"))
        table = torch.randn_like(scores)
        g, selected = capture_with_backend("aten", step, table)
        for pos in (0, 12, 5):
            scores.normal_()
            scores[:, pos] = 100
            g.replay()
            self.assertTrue(torch.equal(selected, step(table)))

    @torch.inference_mode()
    def test_nonfinal_axis(self):
        x = torch.randn(4, 7, device="mps")

        def step(x):
            values, ids = x.sort(dim=0, stable=True)
            return values, x.gather(0, ids)

        g, y = capture_with_backend("aten", step, x)
        for _ in range(3):
            x.normal_().round_()
            g.replay()
            torch.testing.assert_close(y, step(x), rtol=0, atol=0)

    @torch.inference_mode()
    def test_all_pairs(self):
        from benchmarks.field.council import PAIRS, replay

        for name in PAIRS:
            with self.subTest(name=name):
                self.assertEqual(replay(name), 3)

    @torch.inference_mode()
    def test_identity_overwrite_invalidates_all_bounds(self):
        scores = torch.randn(2, 13, device="mps")
        replacement = torch.full((2, 2), 7, dtype=torch.int64, device="mps")

        def step(overwrite_view):
            ids = scores.topk(2).indices
            alias = ids.view(2, 2)
            dest, source = (alias, ids) if overwrite_view else (ids, alias)
            dest.copy_(replacement)
            return scores.gather(1, source)

        for flag in (False, True):
            with self.subTest(view=flag), self.assertRaises(Unsupported):
                capture_with_backend("aten", step, flag)


@unittest.skipUnless(torch.backends.mps.is_available(), "requires MPS")
class Lowering(unittest.TestCase):
    @torch.inference_mode()
    def test_dynamic_score_forms(self):
        from benchmarks.field.council import attention

        for name in ("upper", "elu", "sub_alpha", "reciprocal"):
            with self.subTest(name=name):
                self.assertEqual(attention(name), 3)

    @unittest.skipUnless(
        shutil.which("clang++") and importlib.util.find_spec("llvmlite"),
        "requires compiler",
    )
    @torch.inference_mode()
    def test_device_code(self):
        from benchmarks.field.council import bits, cuda, extension

        for op in ("popc.b64", "brev.b64", "clz.b32"):
            self.assertEqual(bits(op), 2)
        self.assertEqual(cuda("__log10f"), 3)
        self.assertEqual(extension("log"), 3)

    @unittest.skipUnless(
        shutil.which("clang++") and importlib.util.find_spec("llvmlite"),
        "requires compiler",
    )
    @torch.inference_mode()
    def test_uninitialized_activation(self):
        from metalport.compiler.extension import resolve

        host = 'torch::Tensor run(torch::Tensor); PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("run",&run);}'
        source = """
        __global__ void shift(const float* x,float* y) { y[0]=x[0]*2+1; }
        torch::Tensor run(torch::Tensor x) {
            auto a=torch::empty_like(x);
            auto b=a.relu();
            auto y=torch::empty_like(x);
            shift<<<1,1>>>(b.data_ptr<float>(),y.data_ptr<float>());
            return y;
        }
        """
        with session("mps") as counts:
            f = resolve(host, source, None, {}).run
            with self.assertRaisesRegex(Unsupported, "ready FP32"):
                f(torch.ones(1, device="mps"))
            self.assertEqual(counts.get("compiler/llvm_metal", 0), 0)
