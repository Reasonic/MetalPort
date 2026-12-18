"""Boundary and rollback tests for the extended compiler benchmark."""

import importlib.util
import shutil
import unittest
from functools import reduce
from operator import xor

import torch

from metalport import cupy_ops as cp
from metalport.compiler import cuda
from metalport.compiler.extension import resolve
from metalport.compiler.frontend import _source
from metalport.runtime import Unsupported, session


def kernel(args, body):
    return cuda(
        'extern "C" __global__ void test(' + args + "){int i=threadIdx.x;" + body + "}",
        "test",
    )


class Guards(unittest.TestCase):
    def test_continuations(self):
        macro = "#define ADD(a,b) ((a) + \\\n (b))\n#undef ADD"
        self.assertNotIn("\\\n", _source(macro))
        for line in (
            "#include <untrusted.h>",
            "__has_include(<x>)",
            '_Pragma("x")',
            "%:include <x>",
        ):
            with self.assertRaises(Unsupported):
                _source(macro.replace("(b))", line))
        with self.assertRaises(Unsupported):
            _source("#undef warpSize")

    @unittest.skipUnless(
        shutil.which("clang++") and importlib.util.find_spec("llvmlite"), "compiler"
    )
    def test_non_reductions_rejected(self):
        for updates in (
            "x[i+1]=atomicAdd(x,1ULL);",
            "atomicAdd(x,1ULL);atomicXor(x,1ULL);",
        ):
            with self.assertRaises(Unsupported):
                kernel("unsigned long long *x", updates)
        # Multiplication now has an integer binary64 implementation.
        # Unsupported trig operations must still fail instead of narrowing to float.
        with self.assertRaisesRegex(Unsupported, "binary64"):
            kernel("double *x", "x[i]=sin(x[i]);")


@unittest.skipUnless(
    torch.backends.mps.is_available()
    and shutil.which("clang++")
    and importlib.util.find_spec("llvmlite"),
    "MPS compiler",
)
class Frontier(unittest.TestCase):
    @torch.inference_mode()
    def test_atomic(self):
        host = [(i << 36) + (2**32 - 1) for i in range(32)]
        y = torch.tensor(host, dtype=torch.int64, device="mps")
        for kind, answer in (
            ("Add", sum(host) + 2**32 - 1),
            ("Xor", reduce(xor, host, 2**32 - 1)),
        ):
            x = torch.tensor([2**32 - 1], device="mps", dtype=torch.int64)
            op = kernel(
                "unsigned long long *x,const unsigned long long *y",
                f"atomic{kind}(x,y[i]);",
            )
            op.launch((1,), (32,), (x, y))
            self.assertEqual(x.item(), answer)
        x = torch.tensor([-1, 0], device="mps", dtype=torch.int32)
        op = kernel(
            "unsigned *x",
            "unsigned a=i==0?5u:0x80000000u;atomicMin(x,a);atomicMax(x+1,a);",
        )
        op.launch((1,), (32,), (x,))
        self.assertEqual(x.tolist(), [5, -(2**31)])

    @torch.inference_mode()
    def test_integer_tables(self):
        y = torch.zeros(32, device="mps", dtype=torch.int32)
        op = kernel(
            "int *y",
            "const unsigned table[5]={9,23,17,13,11}; unsigned x=table[i%5]; y[i]=__builtin_rotateleft32(x,i);",
        )
        op.launch((1,), (32,), (y,), full=True)
        expected = []
        for i in range(32):
            x = [9, 23, 17, 13, 11][i % 5]
            expected.append((((x << i) | (x >> (32 - i))) + 2**31) % 2**32 - 2**31)
        self.assertEqual(y.tolist(), expected)

    @torch.inference_mode()
    def test_dynamic_shared(self):
        x = torch.tensor(
            [2**40 + i for i in range(32)], device="mps", dtype=torch.int64
        )
        y = torch.zeros_like(x)
        op = kernel(
            "long long *x,long long *y",
            "extern __shared__ long long a[]; a[i]=x[i]; __syncthreads(); y[i]=a[i^1];",
        )
        op.launch((1,), (32,), (x, y), shared_mem=256)
        self.assertEqual(y.tolist(), [2**40 + (i ^ 1) for i in range(32)])
        with self.assertRaises(Unsupported):
            op.launch((1,), (32,), (x, y), shared_mem=252)

    @torch.inference_mode()
    def test_tickets(self):
        op = kernel(
            "unsigned long long *x,unsigned long long *y", "y[i]=atomicAdd(x,1ULL);"
        )
        x = torch.tensor([2**34], device="mps", dtype=torch.int64)
        y = torch.zeros(64, device="mps", dtype=torch.int64)
        op.launch((1,), (64,), (x, y))
        self.assertEqual(sorted(y.tolist()), list(range(2**34, 2**34 + 64)))
        x.fill_(2**32 - 2)
        y.fill_(17)
        with self.assertRaises(Unsupported):
            op.launch((1,), (64,), (x, y))
        self.assertEqual(x.item(), 2**32 - 2)
        self.assertEqual(y.tolist(), [17] * 64)

    @torch.inference_mode()
    def test_shared(self):
        host = [(i << 33) + i * i for i in range(32)]
        x = torch.tensor(host, dtype=torch.int64, device="mps")
        y = torch.zeros_like(x)
        args = "unsigned long long *x,unsigned long long *y"
        op = kernel(
            args,
            "__shared__ unsigned long long a[32]; a[i]=x[i];__syncthreads(); y[i]=a[31-i];",
        )
        op.launch((1,), (32,), (x, y))
        self.assertEqual(y.tolist(), host[::-1])
        op = kernel(args, "y[i]=__shfl_xor_sync(0xffffffffu,x[i],7);")
        op.launch((1,), (32,), (x, y))
        self.assertEqual(y.tolist(), [host[i ^ 7] for i in range(32)])
        op = kernel(
            args,
            "__shared__ unsigned long long a[2]; if(i<2)a[i]=0;__syncthreads();atomicXor(a+(i%2),x[i]);__syncthreads();if(i<2)y[i]=a[i];",
        )
        op.launch((1,), (32,), (x, y))
        self.assertEqual(y.tolist()[:2], [reduce(xor, host[j::2]) for j in range(2)])

    @torch.inference_mode()
    def test_votes(self):
        for name, want in [("and", 0), ("or", 1), ("count", 19)]:
            op = kernel(
                "int *out,unsigned char limit",
                f"int a=__syncthreads_{name}(i<limit); if(!i)out[0]=a;",
            )
            y = torch.zeros(1, dtype=torch.int32, device="mps")
            op.launch((1,), (64,), (y, cp.uint8(19)))
            self.assertEqual(y.item(), want)

    @torch.inference_mode()
    def test_fresh_buffer(self):
        from metalport.compiler.launch import run

        for code, ok in [
            ("y[i]=i;__syncthreads();y[i]+=y[i];", True),
            ("y[i]+=1;", False),
            ("y[i]=i;__syncthreads();y[i]+=y[0];", False),
        ]:
            op = kernel("int *y", code)
            y = torch.full((32,), 42, dtype=torch.int32, device="mps")
            if ok:
                run(op, (1,), (32,), (y,), full=True, shared_mem=0, temporary={})
                self.assertEqual(y.tolist(), list(range(0, 64, 2)))
            else:
                with self.assertRaises(Unsupported):
                    run(op, (1,), (32,), (y,), full=True, shared_mem=0, temporary={})
                self.assertEqual(y.tolist(), [42] * 32)

    @torch.inference_mode()
    def test_inout(self):
        x = torch.full((32,), 3, dtype=torch.int32, device="mps")
        op = kernel("int *x", "if(i>0)x[i]=x[0]+i;")
        op.launch((1,), (32,), (x,))
        self.assertEqual(x.tolist(), list(range(3, 35)))
        op = kernel("int *x", "x[i]=x[0]+i+1;")
        with self.assertRaises(Unsupported):
            op.launch((1,), (32,), (x,))
        self.assertEqual(x.tolist(), list(range(3, 35)))

    @torch.inference_mode()
    def test_casts(self):
        x = torch.tensor(
            [2**26 + 1, -(2**26) - 1, 4, -4], dtype=torch.int32, device="mps"
        )
        y = torch.zeros_like(x)
        op = kernel("int *x,int *y", "y[i]=int(double(x[i])+0.25);")
        op.launch((1,), (4,), (x, y))
        self.assertEqual(y.tolist(), [2**26 + 1, -(2**26), 4, -3])
        z = torch.full((3,), 12, dtype=torch.uint8, device="mps")
        op = kernel("float *x,unsigned char *z", "z[i]=(unsigned char)x[i];")
        with self.assertRaises(Unsupported):
            op.launch((1,), (3,), (torch.tensor([2.0, 3.0, 300.0], device="mps"), z))
        self.assertEqual(z.tolist(), [12] * 3)

    @torch.inference_mode()
    def test_binding(self):
        src = """
        __global__ void copyx(float*x,float*y,int n){int i=threadIdx.x;if(i<n && x)y[i]=2*x[i];}
        torch::Tensor foo(torch::Tensor x){
            auto sizes=x.sizes();
            int n=sizes[0]*sizes[1];
            auto out=torch::zeros_like(x);
            copyx<<<1,32>>>(x.data_ptr<float>(),out.data_ptr<float>(),n);
            return out.mean();
        }"""
        fn = resolve("torch::Tensor foo(torch::Tensor);", src, ["foo"], {}).foo
        x = torch.arange(12, dtype=torch.float32, device="mps").reshape(4, 3)
        self.assertEqual(fn(x).item(), 11)
        with session("mps"):
            a = cp.asarray(x)
            y = cp.concatenate([a, cp.reshape(a, (4, 3))], 1)
            torch.testing.assert_close(y._value, torch.cat([x, x], 1))
            with self.assertRaises(Unsupported):
                cp.concatenate([a, cp.asarray(x.int())])
