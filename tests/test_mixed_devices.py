"""Precision agreements, retained reductions and dynamic profile ownership."""
import ast
import json
from importlib.util import find_spec
from pathlib import Path
import sys
import tempfile
import unittest

import torch

from metalport.compiler.block_ops import BlockKernel, Grid
from metalport.peer import pack
from metalport.runtime import Unsupported
from metalport.staged_pair import Pair, _unpack
from metalport.trt_source import SourceEngine


class Agreement(unittest.TestCase):
    def test_mixed_and_mismatch(self):
        script = """
import sys,torch
from metalport.staged_pair import Responder
peer=Responder(sys.stdin.buffer,sys.stdout.buffer)
for dtype in (torch.float16, torch.bfloat16, torch.float32):
    x=torch.tensor([-.25, 8.5], dtype=dtype)
    y=peer.run("all_reduce",x)
    assert y.dtype == x.dtype and torch.equal(y,x+x)
try:
    peer.run('send_recv',x.half())
except ValueError:
    assert peer.failed
else:
    raise AssertionError('expected a dtype mismatch')
"""
        pair = Pair([sys.executable, "-u", "-c", script])
        self.addCleanup(pair.link.abort)
        for dtype in (torch.float16, torch.bfloat16, torch.float32):
            x = torch.tensor([-.25, 8.5], dtype=dtype)
            y = pair.run("all_reduce", x)
            self.assertEqual(x.dtype, y.dtype)
            self.assertTrue(torch.equal(y, x + x))
        with self.assertRaises(ValueError):
            pair.run("send_recv", x.bfloat16())
        self.assertEqual(pair.link.state, "closed")

    def test_bad_narrow_input(self):
        for dtype in (torch.float16, torch.bfloat16):
            with self.assertRaises(ValueError):
                _unpack(pack(torch.tensor([1.00001])), torch.empty(1, dtype=dtype))

    def test_reduction_options(self):
        x = torch.arange(16, dtype=torch.float32).reshape(4, 4)
        for name, op in (("tl.sum", torch.sum), ("tl.min", torch.amin), ("tl.max", torch.amax)):
            for axis in (-2, -1, 0, 1):
                for keep in (True, False):
                    y = Grid().call(name, [x], dict(axis=axis, keep_dims=keep))
                    self.assertTrue(torch.equal(y, op(x, axis, keepdim=keep)))
        for kw in [dict(axis=2), dict(axis=True), dict(axis=1, keep_dims=1),
                   dict(axis=0, return_indices=True)]:
            with self.assertRaises(Unsupported):
                Grid().call("tl.max", [x], kw)


@unittest.skipUnless(torch.backends.mps.is_available(), "MPS required")
class Device(unittest.TestCase):
    @torch.inference_mode()
    def test_kept_axis_and_guards(self):
        template = """
@triton.jit
def normalize(X,Y):
    a = tl.make_block_ptr(X, (4, 4), (4, 1), (0, 0), (4, 4), (1, 0))
    b = tl.make_block_ptr(Y, (4, 4), (4, 1), (0, 0), (4, 4), (1, 0))
    x = tl.load(a)
    y = x - tl.min(x, axis=-1, keep_dims=True)
    tl.store(b, y / tl.sum(y, 1, keep_dims=True))
"""
        x = torch.arange(16, device="mps", dtype=torch.float32).reshape(4, 4)
        out = torch.full((17,), -1., device="mps")
        BlockKernel(ast.parse(template).body[0])[1,](x, out)
        torch.testing.assert_close(out[:16].cpu(), torch.arange(4).repeat(4) / 6)
        self.assertEqual(out[-1].item(), -1)
        out.fill_(-2)
        invalid = template.replace("axis=-1", "axis=-3")
        with self.assertRaises(Unsupported):
            BlockKernel(ast.parse(invalid).body[0])[1,](x, out)
        self.assertTrue((out == -2).all())

    @torch.inference_mode()
    def test_extension_dispatch(self):
        from benchmarks.field.two_devices.packed import fixture, kernel, reference
        from metalport.compiler import use_compiler
        from metalport.extension_ops import load_inline
        import metalport
        with use_compiler(), metalport.enable("mps"):
            for half in ("lo", "hi"):
                for vector in (True, False):
                    source = kernel(half, "s", vector)
                    sig = "void run(torch::Tensor a,torch::Tensor b,torch::Tensor c,torch::Tensor out)"
                    src = source + "\n" + sig + """{
                        packed<<<1,256>>>(a.data_ptr<int>(), b.data_ptr<int>(),
                                          c.data_ptr<int>(), out.data_ptr<int>());
                    }"""
                    op = load_inline(f"halfword_{half}_{int(vector)}", sig+";", src, functions=["run"])
                    data = fixture(184)
                    args = [torch.from_numpy(x.copy()).to("mps") for x in data]
                    result = torch.zeros_like(args[0])
                    op.run(*args, result)
                    ref = torch.from_numpy(reference(data, half, "s", "s"))
                    self.assertTrue(torch.equal(result.cpu(), ref))

    @unittest.skipUnless(find_spec("onnx"), "optional ONNX")
    @torch.inference_mode()
    def test_batch_cache(self):
        from benchmarks.field.rtx.project import MODEL, CODE
        report = json.loads(Path("evidence/field/rtx/plugin.json").read_bytes())
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "base.onnx"
            path.write_bytes(MODEL)
            sources = {("metalport", "ShiftSquare", "1"): (CODE, "shift", "square")}
            engine = SourceEngine(path, report, sources=sources)
        for bad in (0, True, -1, 33):
            with self.assertRaises(Unsupported):
                engine.capture_profile(max_cached_shapes=bad)
        cache = engine.capture_profile(max_cached_shapes=2)
        saved = []
        for i, n in enumerate([1, 9, 1, 3]):
            named = {"features": torch.arange(n*3, device="mps").float().reshape(n, 3) + i}
            x = named["features"]
            buf = torch.empty(n, 2, device="mps")
            y = cache(named, workspace=buf)["scores"]
            expected = engine(named, workspace=buf)["scores"]
            x.fill_(0.)
            saved.append((y, expected))
        self.assertEqual(cache.cached_batches, (1, 3))
        x = torch.ones((4, 3), device="mps")
        for work in (x.flatten()[:8].reshape(4, 2), x.clone(), None):
            with self.assertRaises(Unsupported):
                cache({"features": x}, workspace=work)
            self.assertEqual(cache.cached_batches, (1, 3))
            self.assertTrue((x == 1).all())
        cache.close()
        cache.close()
        self.assertEqual(cache.cached_batches, ())
        with self.assertRaises(Unsupported):
            cache({"features": x}, workspace=torch.empty(4, 2, device="mps"))
        for y, ref in saved:
            self.assertTrue(torch.equal(y, ref))
