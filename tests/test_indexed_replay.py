"""Check bounded lowering, native buffer types and transactional state replay."""

from importlib.util import find_spec
import shutil
import unittest

import torch

from benchmarks.field import indexed
from metalport.compiler import cuda
from metalport.compiler.attention import compile_attention
from metalport.graph import capture_dynamic
from metalport.runtime import Unsupported

MPS = torch.backends.mps.is_available()
CLANG = bool(shutil.which("clang++") and find_spec("llvmlite"))


class Lowering(unittest.TestCase):
    def test_invalid_masks(self):
        for mask in (
            lambda b, h, i, j: (i << -1) < j,
            lambda b, h, i, j: (i >> 32) > j,
            lambda b, h, i, j: (i << j) == 0,
            lambda b, h, i, j: torch.fmod(i, 0) == j,
            lambda b, h, i, j: torch.floor_divide(i, j) == 0,
            lambda b, h, i, j: torch.logical_not(i.float()),
            lambda b, h, i, j: torch.bitwise_and(i, j) == j and j == 0,
        ):
            with self.subTest(mask=mask), self.assertRaises(Unsupported):
                compile_attention(None, mask)

    @unittest.skipUnless(CLANG, "requires Clang and llvmlite")
    def test_folded_bitcast(self):
        for dtype, expr, abi in (
            ("int", "__float_as_int(__int2float_rn(x[i]))", "i32"),
            ("float", "__int2float_rn(x[i])", "float"),
        ):
            source = f'extern "C" __global__ void f(int *x,{dtype} *out){{int i=threadIdx.x; out[i]={expr};}}'
            self.assertEqual(cuda(source, "f").parameters[1], ("write", abi))

    @unittest.skipUnless(MPS and CLANG, "requires MPS and the CUDA frontend")
    def test_integer_intrinsics(self):
        for name in indexed.INTRINSICS:
            with self.subTest(name=name):
                indexed.device_math(name, 300713)

    @unittest.skipUnless(MPS, "requires MPS")
    def test_integer_masks(self):
        for name in indexed.MASKS:
            with self.subTest(name=name):
                indexed.mask_test(name, 300713)


@unittest.skipUnless(MPS, "requires MPS")
class Replay(unittest.TestCase):
    def test_state_panel(self):
        for name in indexed.UPDATES:
            with self.subTest(name=name):
                indexed.state_test(name, 300713)

    @torch.inference_mode()
    def test_unsafe_windows(self):
        class Windows(torch.nn.Module):
            def forward(self, bank, x):
                bank.unfold(0, 4, 2).add_(x[0])
                return bank, x

        args = (torch.ones(10, device="mps"), torch.ones(3, device="mps"))
        with self.assertRaises(Unsupported):
            capture_dynamic(
                Windows().eval(),
                args,
                ({}, {0: torch.export.Dim("batch", min=1, max=5)}),
                mutable_inputs=(0,),
                state_mode="journal",
            )
        self.assertTrue(torch.all(args[0] == 1))

    @torch.inference_mode()
    def test_nonleading_functional_reduction(self):
        class Pool(torch.nn.Module):
            def forward(self, bank, ids, x):
                return bank.index_reduce(1, ids, x, "mean", include_self=False)

        net = Pool().eval()
        n = torch.export.Dim("rows", min=1, max=6)
        bank = torch.randn(2, 7, 3)
        rows = torch.tensor([0, 2, 2, 4, 2, 6], dtype=torch.int32)
        x = torch.randn(2, 6, 3)

        def args(k):
            return bank.to("mps"), rows[:k].to("mps"), x[:, :k].contiguous().to("mps")

        graph = capture_dynamic(net, args(3), ({}, {0: n}, {1: n}))
        for k in (1, 6):
            b, idx, v = args(k)
            ref = net(bank, rows[:k], x[:, :k])
            torch.testing.assert_close(graph.replay(b, idx, v).cpu(), ref)
            self.assertTrue(torch.equal(b.cpu(), bank))
            with self.assertRaisesRegex(Unsupported, "index"):
                graph.replay(b, idx + 7, v)

    @torch.inference_mode()
    def test_write_bounds_and_ownership(self):
        class Cache(torch.nn.Module):
            def forward(self, bank, idx, x):
                bank[0].zero_()
                bank.index_reduce_(0, idx, x, "amax")
                return bank

        net = Cache().eval()
        n = torch.export.Dim("rows", min=1, max=4)
        bank = torch.randn(8, 4, device="mps")
        ids = torch.tensor([0, 3, 3], device="mps")
        x = torch.randn(3, 4, device="mps")
        before = bank.clone()
        shapes = ({}, {0: n}, {0: n})
        with self.assertRaises(Unsupported):
            capture_dynamic(net, (bank, ids, x), shapes)
        graph = capture_dynamic(
            net, (bank, ids, x), shapes, mutable_inputs=(0,), state_mode="journal"
        )
        for bad in (ids - 1, ids + 5):
            with self.assertRaisesRegex(Unsupported, "index"):
                graph.replay(bank, bad, x)
            self.assertTrue(torch.equal(before, bank))
        expected = net(before.cpu(), ids.cpu(), x.cpu())
        self.assertTrue(torch.equal(graph.replay(bank, ids, x).cpu(), expected))

    @torch.inference_mode()
    def test_channels_last_batch(self):
        class Downsample(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.conv = torch.nn.Conv2d(4, 8, 2, stride=2, bias=False)

            def forward(self, x, bank):
                result = self.conv(x.permute(0, 3, 1, 2))
                bank.add_(1.0)
                return result

        net = Downsample().eval().to("mps")
        x = torch.randn(4, 18, 14, 4, device="mps")
        bank = torch.zeros(2, device="mps")
        graph = capture_dynamic(
            net,
            (x[:2], bank),
            ({0: torch.export.Dim("batch", min=1, max=4)}, {}),
            mutable_inputs=(1,),
            state_mode="journal",
        )
        targets = [n.target for n in graph.program.graph.nodes]
        self.assertIn(torch.ops.aten.conv2d.default, targets)
        self.assertNotIn(torch.ops.metalport.symbolic_conv2d.default, targets)
        for batch in (1, 4):
            got = graph.replay(x[:batch], bank)
            ref = net.conv(x[:batch].permute(0, 3, 1, 2))
            self.assertTrue(torch.equal(got, ref))
            self.assertEqual(got.stride(), ref.stride())
