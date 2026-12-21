"""Device ownership, nested replay and bounded score regressions."""

import gc
import unittest
import weakref
from unittest.mock import patch
import torch
import metalport
from metalport import cupy_ops as cp
from metalport.compiler import use_compiler
from metalport.compiler.fuse_attention import _bounded_product
from metalport.graph import graph_pool_handle, capture_in_pool, capture_dynamic
from metalport.runtime import Unsupported
from metalport.queue_bridge import _REVISION


class Choice(torch.nn.Module):
    def forward(self, a, b, x):
        def inner(y, p):
            return torch.cond(p, lambda z: z.sin(), lambda z: z.cos(), (y,))

        return torch.cond(a, inner, lambda y, p: y.square(), (x, b))


@unittest.skipUnless(torch.backends.mps.is_available(), "MPS")
class Runtime(unittest.TestCase):
    @torch.inference_mode()
    def test_branches(self):
        flag = torch.tensor(False, device="mps")
        x = torch.randn(5, 3, device="mps")
        model = Choice().eval()
        g = capture_dynamic(
            model, (flag, ~flag, x), ({}, {}, {0: torch.export.Dim("n", min=2, max=9)})
        )
        with patch.object(
            model, "forward", side_effect=AssertionError("Python fallback")
        ):
            for n in range(2, 10):
                x = torch.randn(n, 3, device="mps")
                a, b = flag ^ (n % 2 == 1), flag ^ (n % 4 > 1)
                ref = x.square() if n % 2 == 0 else (x.sin() if n % 4 > 1 else x.cos())
                self.assertTrue(torch.equal(g.replay(a, b, x), ref))

    @torch.inference_mode()
    def test_pool(self):
        pool = graph_pool_handle()
        handle = weakref.ref(pool)
        x = torch.arange(96, device="mps", dtype=torch.float32)

        def build(pool, buf):
            return capture_in_pool(pool, "mpsgraph", lambda z: (z + 1).square(), buf)

        a, y = build(pool, x)
        before = pool.scratch_bytes
        b, z = build(pool, x)
        self.assertEqual(before, pool.scratch_bytes)
        self.assertNotEqual(y.data_ptr(), z.data_ptr())
        del pool
        a.replay()
        a.reset()
        del a
        self.assertIsNotNone(handle())
        x.add_(1)
        b.replay()
        self.assertTrue(torch.equal(y.cpu(), x.cpu().square()))
        self.assertTrue(torch.equal(z.cpu(), (x.cpu() + 1).square()))
        b.reset()
        del b
        gc.collect()
        self.assertIsNone(handle())

    @torch.inference_mode()
    def test_masks(self):
        q = torch.randn(2, 3, 11, 16, device="mps")
        k, v = torch.randn(2, 2, 3, 13, 16, device="mps").unbind()
        bias = torch.randn(1, 1, 11, 13, device="mps")
        bias[:, :, 4] = -torch.inf
        with metalport.enable("mps"):
            out = _bounded_product(q, k, v, bias, 0.25, safe=True)
            ref = torch.nn.functional.scaled_dot_product_attention(
                q.cpu().double(),
                k.cpu().double(),
                v.cpu().double(),
                bias.cpu().double(),
            )
            torch.testing.assert_close(out.cpu(), ref.float(), atol=1e-6, rtol=1e-5)
            self.assertFalse(out[:, :, 4].count_nonzero())
            self.assertTrue(
                _bounded_product(q, k, v, bias, 0.25)[:, :, 4].isnan().all()
            )
            self.assertIsNone(
                _bounded_product(q.half(), k.half(), v.half(), None, 0.25)
            )
            wide = q[:, :, :1].expand(2, 3, 1024, 16)
            self.assertIsNone(_bounded_product(wide, wide, wide, None, 0.25))

    @torch.inference_mode()
    def test_borrow(self):
        with use_compiler(), metalport.enable("mps"):
            x = torch.arange(54, device="mps", dtype=torch.float32).reshape(6, 9)
            view = x[1:5, 2:7]
            a = cp.from_dlpack(view, copy=False)
            self.assertIs(cp._tensor(a), view)
            with self.assertRaises(Unsupported):
                a.__dlpack__()
            clone = torch.from_dlpack(a.__dlpack__(copy=True))
            del view, x
            gc.collect()
            cp._tensor(a).zero_()
            self.assertTrue(
                torch.equal(clone.cpu(), torch.arange(54).reshape(6, 9)[1:5, 2:7])
            )
            t = torch.arange(40, device="mps", dtype=torch.float32)
            wrapped = cp.from_dlpack(t)
            capsule = wrapped.__dlpack__()
            alias = torch.from_dlpack(capsule)
            del wrapped
            gc.collect()
            alias.fill_(7)
            self.assertTrue((t == 7).all())
            with self.assertRaises((RuntimeError, ValueError)):
                torch.from_dlpack(capsule)
            with self.assertRaises(Unsupported):
                cp.from_dlpack(capsule)

    @unittest.skipUnless(torch.version.git_version == _REVISION, "native streams")
    @torch.inference_mode()
    def test_readers(self):
        with use_compiler(), metalport.enable("mps", native_streams=True) as session:
            root = session.default_queue()
            readers = [session.new_stream(), session.new_stream()]
            answers = []
            for i in range(32):
                base = torch.full((1026,), float(i), device="mps")
                arr = cp.from_dlpack(base[1:-1], copy=False)
                event = root.record_event()
                pending = []
                for j, q in enumerate(readers):
                    with q.select():
                        q.wait_event(event)
                        t = cp._tensor(arr)
                        answers.append(t * (j + 1) + 1)
                        q.retain(t)
                        pending.append(q.record_event())
                del arr, t, base
                for done in pending:
                    root.wait_event(done)
                torch.full((1026,), -1.0, device="mps")
            root.synchronize()
            for i, t in enumerate(answers):
                self.assertTrue((t == (i // 2) * (1 + i % 2) + 1).all())


class Modules(unittest.TestCase):
    from pathlib import Path

    fixture = Path(__file__).resolve().parents[1] / "benchmarks/field/bitops/linked.ptx"

    def test_malformed(self):
        from metalport.compiler.ptx import _entries

        text = self.fixture.read_text()
        for old, new in [
            ("adjust,", "bad,"),
            ("align 4 .u32", "align 2 .u32"),
            ("13;", "4294967296;"),
            ("second(", "first("),
            ("tmp, [bias]", "tmp, [bias+4]"),
            (".u64 dest", ".u64 bias"),
            ("add.u32 retv", "add.u64 retv"),
            ("tmp, [bias]", "tmp, [none]"),
        ]:
            with self.subTest(old=old), self.assertRaises(Unsupported):
                _entries(text.replace(old, new))

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS")
    @torch.inference_mode()
    def test_linked(self):
        with use_compiler(), metalport.enable("mps", root=self.fixture.parent):
            module = cp.RawModule(path=str(self.fixture))
            with self.assertRaises(Unsupported):
                module.get_function("adjust")
            x = torch.arange(64, device="mps", dtype=torch.int32)
            y = torch.empty_like(x)
            for name, sign in [("second", -1), ("first", 1)]:
                op = module.get_function(name)
                for n in (1, 16, 32, 64):
                    y.fill_(-5)
                    op((1,), (n,), (cp.asarray(x), 7, cp.asarray(y)), shared_mem=n * 4)
                    ref = x.cpu() + 13 + 7 * sign
                    ref[n:] = -5
                    self.assertTrue(torch.equal(y.cpu(), ref))
                for args, size in [
                    ((cp.asarray(x), 1, cp.asarray(y)), 124),
                    ((cp.asarray(x), cp.asarray(y), 7), 128),
                ]:
                    with self.assertRaises(Unsupported):
                        op((1,), (32,), args, shared_mem=size)
                    self.assertTrue(torch.equal(y.cpu(), ref))
