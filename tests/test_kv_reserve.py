"""Check the Transformers cache hook and the boundaries of storage reuse."""

from contextlib import contextmanager, redirect_stderr
from importlib.util import find_spec
from io import StringIO
from tempfile import TemporaryDirectory
import unittest

import torch
import metalport
from metalport.__main__ import main
from metalport._compiler_state import reserve_kv
from metalport.compiler import use_compiler
from metalport.runtime import Unsupported


class Options(unittest.TestCase):
    def test_scope(self):
        with self.assertRaises(Unsupported), use_compiler(reserve_kv=1):
            self.fail()
        with use_compiler(reserve_kv=True):
            self.assertTrue(reserve_kv.get())
            with use_compiler():
                self.assertFalse(reserve_kv.get())
            self.assertTrue(reserve_kv.get())
        self.assertFalse(reserve_kv.get())

    def test_cli_requires_compiler(self):
        err = StringIO()
        with redirect_stderr(err), self.assertRaises(SystemExit):
            main(["run", "--reserve-kv", "inference.py"])
        self.assertIn("--reserve-kv requires --compiler", err.getvalue())


@unittest.skipUnless(
    torch.backends.mps.is_available() and find_spec("transformers"),
    "Needs MPS and Transformers",
)
class CacheTests(unittest.TestCase):
    def setUp(self):
        import transformers

        if not transformers.__version__.startswith("4.57."):
            self.skipTest("Requires Transformers 4.57")
        from transformers import modeling_utils  # noqa: F401
        from transformers.cache_utils import DynamicLayer

        self.cls = DynamicLayer

    @contextmanager
    def session(self, reserve=True):
        with (
            TemporaryDirectory() as root,
            use_compiler(reserve_kv=reserve),
            metalport.enable("mps", root=root) as state,
        ):
            yield state

    def test_hook_restored(self):
        original = self.cls.update
        with self.session(False):
            self.assertIs(self.cls.update, original)
        with self.assertRaisesRegex(ValueError, "abort"), self.session():
            self.assertIsNot(self.cls.update, original)
            raise ValueError("abort")
        self.assertIs(self.cls.update, original)

    def test_growth(self):
        x = torch.arange(769 * 8, device="mps", dtype=torch.float32).reshape(
            1, 2, 769, 4
        )
        with self.session() as state:
            layer = self.cls()
            layer.update(x[:, :, :512], -x[:, :, :512])
            for token in x[:, :, 512:].split(1, dim=2):
                k, v = layer.update(token, -token)
            self.assertTrue(torch.equal(k, x))
            self.assertTrue(torch.equal(v, -x))
            self.assertEqual(state.counts["compiler/kv_reserve"], 2)
            self.assertEqual(state.counts["compiler/kv_reuse"], 255)

    def test_crop_reorder_and_retained_views(self):
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            x = torch.randn(2, 3, 512, 8, device="mps", dtype=dtype)
            token = x[:, :, :1]
            with self.subTest(dtype=dtype), self.session() as state:
                layer = self.cls()
                layer.update(x, -x)
                first, _ = layer.update(token, -token)
                before, _ = layer.update(token, -token)
                self.assertEqual(first.data_ptr(), before.data_ptr())
                layer.crop(-1)
                after, _ = layer.update(-token, token)
                self.assertNotEqual(after.data_ptr(), before.data_ptr())
                self.assertTrue(torch.equal(before, torch.cat((x, token, token), 2)))
                order = torch.tensor([1, 0], device="mps")
                layer.reorder_cache(order)
                k, v = layer.update(token, -token)
                expected = torch.cat((after.index_select(0, order), token), 2)
                self.assertTrue(torch.equal(k, expected))
                self.assertTrue(torch.equal(v, -expected))
                self.assertEqual(state.counts["compiler/kv_reserve"], 3)
                self.assertEqual(state.counts["compiler/kv_reuse"], 1)

    def test_bulk_update_after_reservation(self):
        x = torch.randn(1, 2, 517, 8, device="mps")
        with self.session() as state:
            layer = self.cls()
            for chunk in x.split((512, 1, 2, 1, 1), dim=2):
                k, v = layer.update(chunk, -chunk)
            self.assertTrue(torch.equal(k, x))
            self.assertTrue(torch.equal(v, -x))
            self.assertEqual(state.counts["compiler/kv_reserve"], 1)
            self.assertEqual(state.counts["compiler/kv_reuse"], 3)

    def test_chunk_growth_and_strides(self):
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype), self.session() as state:
                layer = self.cls()
                x = torch.randn(2, 777, 3, 32, device="mps", dtype=dtype).transpose(
                    1, 2
                )
                pos = 0
                for n in (512, 3, 5, *([8] * 31), 7, 2):
                    t = x[:, :, pos : pos + n]
                    pos += n
                    k, v = layer.update(t, -t)
                    self.assertTrue(torch.equal(k, x[:, :, :pos]))
                    self.assertTrue(torch.equal(v, -k))
                self.assertEqual(state.counts["compiler/kv_reserve"], 2)
                self.assertEqual(state.counts["compiler/kv_reuse"], 33)
                # Appending from the same allocation must not overwrite source views.
                source = k[:, :, :2]
                expected = torch.cat((k, source), 2)
                k, v = layer.update(source, v[:, :, :2])
                self.assertTrue(torch.equal(k, expected))
                self.assertTrue(torch.equal(v, -k))
                self.assertEqual(state.counts["compiler/kv_reserve"], 3)

    def test_fallbacks(self):
        class Custom(self.cls):
            pass

        with self.session() as state:
            for cls, device, size, extra in (
                (self.cls, "cpu", 512, 1),
                (Custom, "mps", 512, 1),
                (self.cls, "mps", 511, 1),
                (self.cls, "mps", 512, 9),
            ):
                layer = cls()
                x = torch.randn(1, 2, size, 8, device=device)
                layer.update(x, -x)
                token = x[:, :, :extra]
                k, v = layer.update(token, -token)
                self.assertTrue(torch.equal(k, torch.cat((x, token), 2)))
                self.assertTrue(torch.equal(v, -k))
            self.assertFalse(
                any(key.startswith("compiler/kv_") for key in state.counts)
            )
