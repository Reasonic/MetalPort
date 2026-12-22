"""Regression checks for bounded blocks, staged ranks and source replay."""

import ast
import hashlib
from importlib.util import find_spec
import json
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

import torch

from metalport.compiler.block_ops import BlockKernel, Grid
from metalport.peer import Link, _packet
from metalport.runtime import Unsupported
from metalport.staged_pair import Pair
from metalport.trt_source import LinearPlugin, SourceEngine


class Pipes(unittest.TestCase):
    def test_frames(self):
        for packet in [b'{"x":{"n":1,"n":2}}', b'{"x":1e500}', b"NaN"]:
            with self.assertRaises(ValueError):
                _packet(packet)
        for n in [True, 255, 65537]:
            with self.assertRaises(ValueError):
                Link([sys.executable], frame_bytes=n)

    def test_backpressure(self):
        link = Link([sys.executable, "-c", "import time;time.sleep(5)"], timeout=0.03)
        self.addCleanup(link.abort)
        with self.assertRaises(ValueError):
            link.send("payload", value="a" * 4096)
        with patch("metalport.peer.os.write", side_effect=BlockingIOError):
            with self.assertRaises(TimeoutError):
                link.send("payload")
        with self.assertRaises(RuntimeError):
            link.send("payload")

    def test_collectives(self):
        code = """
import sys,torch
from metalport.staged_pair import Responder
r=Responder(sys.stdin.buffer,sys.stdout.buffer)
x=torch.ones(120,100)*3
for op in ('broadcast','all_reduce','all_gather','reduce_scatter','send_recv'):
    y=r.run(op,x,root=int(op=='broadcast'))
    x.zero_()
    assert y.flatten()[0].item()==dict(broadcast=3,all_reduce=5,all_gather=2,reduce_scatter=5,send_recv=2)[op]
    x.fill_(3)
"""
        pair = Pair([sys.executable, "-u", "-c", code])
        self.addCleanup(pair.link.abort)
        x = torch.full((100, 120), 2.0).T
        for op, t, r in [
            ("broadcast", x, 2),
            ("send_recv", x.long(), 0),
            ("reduce_scatter", x[:1], 0),
            ("all_reduce", x * float("nan"), 0),
        ]:
            with self.assertRaises(ValueError):
                pair.run(op, t, root=r)
        expected = dict(
            broadcast=x + 1,
            all_reduce=x + 3,
            all_gather=torch.stack([x, x + 1]),
            reduce_scatter=x[:60] + 3,
            send_recv=x + 1,
        )
        for op, ref in expected.items():
            result = pair.run(op, x, root=int(op == "broadcast"))
            self.assertTrue(torch.equal(result, ref))
            result.zero_()
            self.assertTrue((x == 2).all())
        self.assertEqual(pair.close(), 0)


BLOCK = """
@triton.jit
def move(X,Y,R,C,A,B,I,J):
    a = tl.make_block_ptr(X, (3, 4), (4, 1), (I, J), (4, 4), (1, 0))
    b = tl.make_block_ptr(Y, (4, 4), (R, C), (A, B), (4, 4), (1, 0))
    z = tl.load(a, boundary_check=(0, 1), padding_option="zero")
    tl.store(b, z, boundary_check=(0, 1))
"""


@unittest.skipUnless(torch.backends.mps.is_available(), "requires MPS")
class Metal(unittest.TestCase):
    def setUp(self):
        self.x = torch.arange(12, device="mps", dtype=torch.float32).view(3, 4)
        self.y = torch.full((4, 6), -91.0, device="mps")

    def run_block(self, source, *args, n=1):
        fn = BlockKernel(ast.parse(source).body[0])
        fn[n,](self.x, self.y, *args)

    @torch.inference_mode()
    def test_checked(self):
        self.run_block(BLOCK, 1, 6, 0, 0, -1, -1)
        ref = torch.zeros(4, 4, device="mps")
        ref[1:, 1:] = self.x[:, :3]
        self.assertTrue(torch.equal(self.y[:, :4], ref.T))
        self.assertTrue((self.y[:, 4:] == -91).all())
        before = self.y.clone()
        self.run_block(BLOCK, 6, 1, 4, 0, 0, 0)
        self.assertTrue(torch.equal(self.y, before))
        self.run_block(BLOCK.replace('"zero"', '"nan"'), 6, 1, 0, 0, -8, -8)
        self.assertTrue(torch.isnan(self.y[:, :4]).all())

    @torch.inference_mode()
    def test_atomic_rejection(self):
        for src, stride, n in [
            (BLOCK, 2, 1),
            (BLOCK, 7, 1),
            (BLOCK, 6, 2),
            (BLOCK.replace("(0, 1)", "(0, 0)"), 6, 1),
            (BLOCK.replace("(0, 1)", "(1,)"), 6, 1),
            (BLOCK.replace(', padding_option="zero"', ""), 6, 1),
        ]:
            with self.assertRaises(Unsupported):
                self.run_block(src, stride, 1, 0, 0, 0, 0, n=n)
            self.assertTrue((self.y == -91).all())

    @torch.inference_mode()
    def test_precision_and_accumulator(self):
        grid = Grid()
        a = torch.arange(256, dtype=torch.float32, device="mps").reshape(16, 16)
        b = torch.eye(16, device="mps")
        acc = grid.call("tl.full", [(16, 16), -1.0], dict(dtype=torch.float32))
        out = grid.call("tl.dot", [a, b], dict(input_precision="ieee", acc=acc))
        self.assertTrue(torch.equal(out, a - 1))
        for kw in [
            {},
            dict(input_precision="tf32"),
            dict(input_precision="ieee", allow_tf32=False),
            dict(input_precision="ieee", acc=acc[0]),
            dict(input_precision="ieee", acc=acc.half()),
        ]:
            with self.assertRaises(Unsupported):
                grid.call("tl.dot", [a, b], kw)
        with self.assertRaises(Unsupported):
            grid.call("tl.full", [(512, 512), 1.0, torch.float32], {})

    @torch.inference_mode()
    def test_plugin_failure(self):
        from benchmarks.field.rtx.project import CODE, PLUGIN

        for code in [
            CODE.replace("if(i<n) y", "if(i+1<n) y"),
            CODE.replace("workspace[i]*workspace[i]", "workspace[i+1]"),
        ]:
            desc = dict(PLUGIN, source=hashlib.sha256(code.encode()).hexdigest())
            plugin = LinearPlugin(
                desc,
                sources={("metalport", "ShiftSquare", "1"): (code, "shift", "square")},
            )
            workspace = torch.full_like(self.x, -91)
            with self.assertRaises(Unsupported):
                plugin(self.x, workspace)
            self.assertTrue((workspace == -91).all())

    @unittest.skipUnless(find_spec("onnx"), "optional ONNX")
    @torch.inference_mode()
    def test_profile(self):
        from benchmarks.field.rtx.project import MODEL

        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "model.onnx"
            path.write_bytes(MODEL)
            report = json.loads(Path("evidence/field/rtx/dynamic.json").read_bytes())
            for change in [
                dict(source="bad"),
                dict(bindings={}),
                dict(profile=[[4, 3], [1, 3], [9, 3]]),
                dict(profile=[[True, 3], [4, 3], [9, 3]]),
            ]:
                with self.assertRaises(Unsupported):
                    SourceEngine(path, report | change)
            engine = SourceEngine(path, report)
        x = self.x.reshape(4, 3)
        for inputs in [
            {"x": x},
            {"features": x.half()},
            {"features": x.T},
            {"features": x.repeat(3, 1)},
        ]:
            with self.assertRaises(Unsupported):
                engine(inputs)
        named = {"features": x}
        g = engine.capture(named)
        previous = g()["scores"]
        baseline = previous.clone()
        x.fill_(2.0)
        self.assertTrue(torch.equal(g()["scores"], engine(named)["scores"]))
        self.assertTrue(torch.equal(previous, baseline))
        x.resize_(3, 3)
        with self.assertRaises(Unsupported):
            g()
        g.close()
        with self.assertRaises(Unsupported):
            g()
