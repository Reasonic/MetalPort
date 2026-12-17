"""Independent controls for new memory, launch, attention and host paths."""

from importlib.util import find_spec
from types import SimpleNamespace
import shutil
import tempfile
import unittest

import torch
import metalport
from metalport.compiler import compile_attention, cuda, use_compiler
from metalport.compiler.extension import resolve
from metalport.attention import flash_attn_with_kvcache
from metalport.runtime import Unsupported
from validation.round134.cache import case
from validation.round133.attention import case as grad_case

MPS = torch.backends.mps.is_available()


@unittest.skipUnless(MPS, "Needs MPS")
class Compositions(unittest.TestCase):
    def setUp(self):
        torch.manual_seed(134)

    def test_wide_gradient(self):
        grad_case(torch.float32, 5, 137, 576, 384, "bias")
        grad_case(torch.float32, 2, 17, 1024, 1024, "bool")
        x = torch.randn(1, 1, 1, 1025, device="mps", requires_grad=True)
        with self.assertRaises(Unsupported):
            compile_attention()(x, x, x)

    @torch.inference_mode()
    def test_long_query_indices(self):
        q = torch.zeros(1, 1, 4101, 17, device="mps")
        k = torch.zeros(1, 1, 11, 17, device="mps")
        v = torch.arange(11, device="mps", dtype=torch.float32).view(1, 1, 11, 1)
        y = compile_attention(mask_mod=lambda b, h, i, j: i % 11 == j)(q, k, v)
        torch.testing.assert_close(y.cpu().flatten(), torch.arange(4101).float() % 11)

    @torch.inference_mode()
    def test_cache_matrix(self):
        with use_compiler(), metalport.enable("mps"):
            for index in range(3):
                case(index, True, False, True, True, True)
                case(index, False, True, False, False, True, False)

    @torch.inference_mode()
    def test_overlap(self):
        with use_compiler(), metalport.enable("mps"):
            buf = torch.randn(1, 32, 1, 65, device="mps")
            before = buf.clone()
            q = torch.randn(1, 1, 1, 64, device="mps")
            with self.assertRaises(Unsupported):
                flash_attn_with_kvcache(
                    q,
                    buf[..., :64],
                    buf[..., 1:],
                    q,
                    q,
                    cache_seqlens=3,
                    return_softmax_lse=True,
                )
            self.assertTrue(torch.equal(before, buf))

    @unittest.skipUnless(find_spec("transformers"), "Needs Transformers")
    def test_combined_masks(self):
        import transformers

        if not transformers.__version__.startswith("4.57."):
            self.skipTest("4.57 required")
        from transformers.masking_utils import (
            ALL_MASK_ATTENTION_FUNCTIONS,
            sliding_window_causal_mask_function,
            or_masks,
        )
        from transformers import modeling_utils
        from metalport.compiler.hf_backend import KEY

        with (
            tempfile.TemporaryDirectory() as root,
            use_compiler(),
            metalport.enable("mps", root=root),
        ):
            q, k, v = [
                torch.randn(2, h, n, d, device="mps")
                for h, n, d in [(4, 5, 32), (2, 17, 32), (2, 17, 21)]
            ]
            pos = torch.arange(43, 48, device="mps")
            keep = torch.ones(2, 17, dtype=torch.bool, device="mps")
            keep[0, :8] = False
            keep[1, :] = False
            f = or_masks(
                sliding_window_causal_mask_function(4),
                lambda b, h, i, j: (j == 32) & (h % 2 == 1),
            )
            pattern = ALL_MASK_ATTENTION_FUNCTIONS[KEY](
                2, pos, 17, 31, mask_function=f, attention_mask=keep
            )
            mod = SimpleNamespace(is_causal=True, training=False)
            sink = torch.tensor([-100.0, -1.0, 1.0, 100.0], device="mps")
            out, _ = modeling_utils.ALL_ATTENTION_FUNCTIONS[KEY](
                mod,
                q,
                k,
                v,
                pattern,
                sliding_window=4,
                softcap=1.5,
                s_aux=sink,
                scaling=0.125,
            )
            a, b, c = [t.cpu().double() for t in (q, k, v)]
            raw = torch.tanh(a @ b.repeat_interleave(2, 1).mT * 0.125 / 1.5) * 1.5
            i = pos.cpu()[:, None]
            j = torch.arange(31, 48)
            visible = (
                ((j <= i) & (j > i - 4))
                | ((j == 32) & (torch.arange(4)[:, None, None] % 2 == 1))
            ) & keep.cpu()[:, None, None, :]
            raw = raw.masked_fill(~visible, -torch.inf)
            ext = torch.cat(
                [raw, sink.cpu().double()[None, :, None, None].expand(2, -1, 5, 1)], -1
            )
            ref = ext.softmax(-1)[..., :-1] @ c.repeat_interleave(2, 1)
            torch.testing.assert_close(
                out.cpu().double(), ref.transpose(1, 2), atol=2.0e-6, rtol=2.0e-6
            )
            for options in (
                dict(sliding_window=-1),
                dict(softcap=float("nan")),
                dict(s_aux=sink[:1]),
            ):
                with self.assertRaises(Unsupported):
                    modeling_utils.ALL_ATTENTION_FUNCTIONS[KEY](
                        mod, q, k, v, pattern, **options
                    )


@unittest.skipUnless(
    MPS and shutil.which("clang++") and find_spec("llvmlite"), "Needs MPS compiler"
)
class Extension(unittest.TestCase):
    @torch.inference_mode()
    def test_byte_bindings(self):
        cpp = "torch::Tensor positive(torch::Tensor x);"
        src = """
        __global__ void threshold(const float* x, TYPE* y, int n) {
            int i=blockIdx.x*blockDim.x+threadIdx.x;
            if(i<n)y[i]=x[i]>0;
        }
        torch::Tensor positive(torch::Tensor x) {
            int n=x.numel();
            auto y=torch::empty({n},torch::device(x.device()).dtype(torch::KIND));
            threshold<<<(n+63)/64,64>>>(x.data_ptr<float>(),y.data_ptr<TYPE>(),n);
            return y;
        }
        """
        x = torch.randn(260, device="mps")[1:]
        for typ, kind, dtype in [
            ("bool", "kBool", torch.bool),
            ("uint8_t", "kUInt8", torch.uint8),
            ("int8_t", "kInt8", torch.int8),
        ]:
            op = resolve(
                cpp, src.replace("TYPE", typ).replace("KIND", kind), ["positive"], {}
            ).positive
            torch.testing.assert_close(op(x), (x > 0).to(dtype))

    @torch.inference_mode()
    def test_byte_negative_and_rollback(self):
        x = torch.arange(-128, 128, dtype=torch.int8, device="mps")
        y = torch.full((258,), 7, dtype=torch.int8, device="mps")
        op = cuda(
            'extern "C" __global__ void f(int8_t *x,int8_t *y){ int i=threadIdx.x;y[i]=x[i]<0?-1:1;}',
            "f",
        )
        op.launch((1,), (256,), (x, y[1:-1]), full=True)
        self.assertEqual(y.tolist(), [7] + [-1] * 128 + [1] * 128 + [7])
        bad = torch.zeros(256, device="mps", dtype=torch.bool)
        with self.assertRaises(Unsupported):
            op.launch((1,), (256,), (x, bad), full=True)
        self.assertFalse(bad.any().item())

    @torch.inference_mode()
    def test_scalar_slots(self):
        params = ",".join(f"int a{i}" for i in range(15))
        f = cuda(
            'extern "C" __global__ void f(float *x,float *y,'
            + params
            + ", long long step,float scale){int i=threadIdx.x;y[i]=x[i]*scale+a14+a0+(int)(step>>34);}",
            "f",
        )
        x = torch.arange(32, device="mps", dtype=torch.float32)
        y = torch.empty_like(x)
        f.launch((1,), (32,), (x, y, *range(-3, 12), 3 << 34, 0.25), full=True)
        torch.testing.assert_close(y, x * 0.25 + 11)

    @torch.inference_mode()
    def test_register_permutation(self):
        from metalport.compiler import from_llvm

        ir = """define ptx_kernel void @rotate(ptr addrspace(1) %x,ptr addrspace(1) %y,
          ptr addrspace(1) %scratch, ptr addrspace(1) %profile) {
          %i=call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
          %a=getelementptr i32,ptr addrspace(1) %x,i32 %i
          %b=getelementptr i32,ptr addrspace(1) %y,i32 %i
          %v=load i32,ptr addrspace(1) %a
          %p=insertelement <8 x i32> zeroinitializer,i32 %v,i64 3
          %q=shufflevector <8 x i32> %p,<8 x i32> poison,<4 x i32> <i32 3,i32 0,i32 1,i32 2>
          %r=add <4 x i32> %q,<i32 7,i32 2,i32 3,i32 4>
          %o=extractelement <4 x i32> %r,i64 0
          store i32 %o,ptr addrspace(1) %b
          ret void
        }
        declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()"""
        x = torch.arange(32, device="mps", dtype=torch.int32)
        y = torch.empty_like(x)
        from_llvm(ir, "rotate", triton_warps=1).launch((1,), (32,), (x, y), full=True)
        self.assertTrue(torch.equal(x + 7, y))
        with self.assertRaises(Unsupported):
            from_llvm(ir.replace("%r,i64 0", "%r,i64 10"), "rotate", triton_warps=1)

    @torch.inference_mode()
    def test_owners_and_stream(self):
        from collections import namedtuple
        from metalport.cupy_ops import RawKernel
        from metalport.placement import resident_kernel

        stream = namedtuple("Stream", "ptr")
        with use_compiler(), metalport.enable("mps") as state:
            with self.assertRaises(Unsupported):
                resident_kernel(lambda x: x)
            fn = resident_kernel(
                RawKernel(
                    'extern "C" __global__ void f(float *x,float *y){int i=threadIdx.x;y[i]=x[i];}',
                    "f",
                )
            )
            x = torch.randn(32, device="mps")
            y = torch.zeros_like(x)
            for args, queue in [
                ([x, y], stream(1)),
                ([x.data_ptr(), y], None),
                ([x, x], None),
            ]:
                with self.assertRaises(Unsupported):
                    fn(grid=(1,), block=(32,), args=args, stream=queue)
                self.assertEqual(y.count_nonzero().item(), 0)
            fn(
                grid=(1,),
                block=(32,),
                args=[x, y],
                stream=stream(state.current_queue()),
            )
            self.assertTrue(torch.equal(x, y))
        with self.assertRaises(Unsupported):
            fn(grid=(1,), block=(32,), args=[x, y])
