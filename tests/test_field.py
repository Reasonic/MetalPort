"""Memory, control-flow and arithmetic contracts for production kernel imports."""

import importlib.util
import shutil
import unittest
from unittest.mock import patch

import torch

from metalport.compiler import OffsetTable, cuda
from metalport.runtime import Unsupported


def kernel(params, body):
    return cuda('extern "C" __global__ void k(' + params + "){" + body + "}", "k")


READY = shutil.which("clang++") and importlib.util.find_spec("llvmlite")


@unittest.skipUnless(READY, "requires clang and llvmlite")
class Translation(unittest.TestCase):
    def test_pointer_escape(self):
        with self.assertRaises(Unsupported):
            kernel("float **out,float *x,float *y,int i", "out[i]=i ? x+i : y+i;")

    def test_no_copy_between_offsets_in_one_buffer(self):
        with self.assertRaises(Unsupported):
            kernel("char *p,int n", "memcpy(p,p+16,n);")


@unittest.skipUnless(
    READY and torch.backends.mps.is_available(), "requires MPS and compiler"
)
class Device(unittest.TestCase):
    def setUp(self):
        guard = torch.inference_mode()
        guard.__enter__()
        self.addCleanup(guard.__exit__, None, None, None)

    def test_full_view_initialization(self):
        from metalport.compiler.extension import resolve

        host = """torch::Tensor rows(torch::Tensor,int);
        PYBIND11_MODULE(TORCH_EXTENSION_NAME,m){m.def("apply",&rows);}"""
        device = """
        __global__ void copy_row(float *x, float *y){int i=threadIdx.x; y[i]=x[i]+1;}
        torch::Tensor rows(torch::Tensor x,int n){
            auto y=at::empty({2,4},x.options());
            auto flat=y.view({8});
            auto alias=flat.view({4,2});
            copy_row<<<1,n>>>(x.data_ptr<float>(),alias.data_ptr<float>());
            return y;
        }"""
        x = torch.arange(8, dtype=torch.float32, device="mps")
        for result in ("y", "flat", "alias"):
            op = resolve(
                host, device.replace("return y;", f"return {result};"), None, {}
            ).apply
            self.assertTrue(torch.equal(op(x, 8).flatten(), x + 1))
            with self.assertRaises(Unsupported):
                op(x, 7)
        with self.assertRaises(Unsupported):
            op = resolve(
                host,
                device.replace("y.view({8})", "y.select(0,0)").replace(
                    "view({4,2})", "view({4})"
                ),
                None,
                {},
            ).apply
            op(x, 4)

    def test_dynamic_copy_and_fill(self):
        op = kernel("char *out,const char *src,int n", "memcpy(out,src,n);")
        x = torch.arange(33, dtype=torch.uint8, device="mps")
        y = torch.full_like(x, 93)
        op.launch((1,), (1,), (y, x, 27))
        gold = x.cpu()
        gold[27:] = 93
        self.assertTrue(torch.equal(gold, y.cpu()))
        for args, lanes in [
            ((y, x, 34), 1),
            ((y, x, -1), 1),
            ((y, x, 9), 2),
            ((y, y, 10), 1),
        ]:
            with self.assertRaises(Unsupported):
                op.launch((1,), (lanes,), args)
            self.assertTrue(torch.equal(gold, y.cpu()))

    def test_unchanged_clamp_does_not_waive_write_checks(self):
        op = kernel(
            "unsigned *x,unsigned limit,int *out",
            "unsigned t=min(*x,limit);if(threadIdx.x==0)*x=t;out[threadIdx.x]=t;",
        )
        x = torch.tensor([4], device="mps", dtype=torch.int32)
        out = torch.zeros(16, device="mps", dtype=torch.int32)
        op.launch((1,), (16,), (x, 7, out))
        self.assertEqual(out.tolist(), [4] * 16)
        with self.assertRaises(Unsupported):
            op.launch((1,), (16,), (x, 1, out))
        self.assertEqual(out.tolist(), [4] * 16)
        self.assertEqual(x.item(), 4)
        op.launch((1,), (1,), (x, 1, out))
        self.assertEqual(x.item(), 1)

    def test_null_table_entries_and_alias(self):
        op = kernel("float **a,int n", "int j=threadIdx.x;if(a[j]!=NULL)a[j][n]+=3;")
        x = torch.ones(3, device="mps")
        y = x.clone()
        op.launch((1,), (3,), ((x, None, y), 2))
        self.assertEqual(x.tolist(), [1, 1, 4])
        self.assertTrue(torch.equal(x, y))
        for data, n in [((x, None, y), 3), ((x, None, x), 1), ((x, 0, y), 1)]:
            with self.assertRaises(Unsupported):
                op.launch((1,), (3,), (data, n))
            self.assertEqual(x.tolist(), [1, 1, 4])

    def test_cupy_nullable_members(self):
        import metalport
        from metalport import cupy_ops as cp
        from metalport.compiler import use_compiler

        code = 'extern "C" __global__ void k(float **a){int j=threadIdx.x;if(a[j]!=NULL)a[j][1]+=2;}'
        x = torch.ones(3, device="mps")
        with use_compiler(), metalport.enable("mps"):
            op = cp.RawKernel(code, "k")
            op((1,), (2,), ((cp.asarray(x), None),))
            self.assertEqual(x.tolist(), [1, 3, 1])
            with self.assertRaises(Unsupported):
                op((1,), (2,), ((cp.asarray(x), 42),))
            self.assertEqual(x.tolist(), [1, 3, 1])

    def test_nullable_split_with_unit_stride(self):
        import metalport
        from metalport import cupy_ops as cp
        from metalport.compiler import use_compiler

        code = """extern "C" __global__ void split(int left, float *a, int right,
                            float *b, int rows, float *input) {
            int i = (blockIdx.x + blockIdx.y * gridDim.x) * blockDim.x + threadIdx.x;
            if (i < (left + right) * rows) {
                int r = i / (left + right), c = i % (left + right);
                if (c < left) {
                    if (a) a[r * left + c] += input[i];
                } else {
                    if (b) b[r * right + c - left] += input[i];
                }
            }
        }"""
        with use_compiler(), metalport.enable("mps"):
            op = cp.RawModule(code=code).get_function("split")
            for n, left_width, right_width in [
                (12, 1, 4),
                (23, 1, 34),
                (9, 7, 1),
                (1, 1, 1),
            ]:
                x = torch.randn(n, left_width + right_width, device="mps")
                a = torch.zeros(n, left_width, device="mps")
                b = torch.zeros(n, right_width, device="mps")
                grid = ((x.numel() + 31) // 32,)

                def run(u, v):
                    op(
                        grid,
                        (32,),
                        (
                            left_width,
                            cp.asarray(u) if u is not None else None,
                            right_width,
                            cp.asarray(v) if v is not None else None,
                            n,
                            cp.asarray(x),
                        ),
                    )

                run(a, b)
                self.assertTrue(torch.equal(torch.cat([a, b], 1), x))
                run(a, None)
                run(None, b)
                self.assertTrue(torch.equal(torch.cat([a, b], 1), x * 2))
                if b.numel() > 1:
                    with self.assertRaises(Unsupported):
                        run(a, b.flatten()[:-1])
                    self.assertTrue(torch.equal(torch.cat([a, b], 1), x * 2))

    def test_integer_boundary_rounding(self):
        op = kernel(
            "int *x,int *y,int *z",
            "int i=blockDim.x*blockIdx.x+threadIdx.x; z[i]=int(x[i]*1.164+y[i]*1.596);",
        )
        x = torch.arange(-16, 240, dtype=torch.int32).repeat_interleave(256)
        y = torch.arange(-128, 128, dtype=torch.int32).repeat(256)
        expected = (x.double() * 1.164 + y.double() * 1.596).int()
        z = torch.zeros_like(x, device="mps")
        op.launch((256,), (256,), (x.to("mps"), y.to("mps"), z))
        self.assertTrue(torch.equal(z.cpu(), expected))

    def test_offset_base_lifetime(self):
        op = kernel("float **out,float *x,int n", "int j=threadIdx.x;out[j]=x+j*n;")
        y = torch.full((3,), -1, dtype=torch.int64, device="mps")
        x = torch.arange(12, device="mps", dtype=torch.float32)
        table = OffsetTable(x, y)
        op.launch((1,), (3,), (table, x, 4))
        self.assertEqual(y.tolist(), [0, 4, 8])
        self.assertTrue(torch.equal(torch.stack(table.members(4)).flatten(), x))
        for base, n in [(x, 6), (x.clone(), 4)]:
            with self.assertRaises(Unsupported):
                op.launch((1,), (3,), (table, base, n))
            self.assertEqual(y.tolist(), [0, 4, 8])
        with self.assertRaises(Unsupported):
            table.members(5)

    def test_ordered_grid_coordinates_and_completion(self):
        op = kernel(
            "double *x, double *old",
            """
            int lane = (threadIdx.z * blockDim.y + threadIdx.y) * blockDim.x + threadIdx.x;
            int group = (blockIdx.z * gridDim.y + blockIdx.y) * gridDim.x + blockIdx.x;
            int i = group * (blockDim.x * blockDim.y * blockDim.z) + lane;
            old[i] = atomicAdd(x, 1.0);
            """,
        )
        self.assertTrue(op.ordered_grid)
        x = torch.zeros(1, dtype=torch.int64, device="mps")
        out = torch.zeros(288, dtype=torch.int64, device="mps")
        op.launch((2, 3, 2), (3, 2, 4), (x, out))
        self.assertEqual(x.cpu().view(torch.float64).item(), 288.0)
        ref = torch.arange(288, dtype=torch.float64)
        self.assertTrue(torch.equal(out.cpu().view(torch.float64), ref))

        def interrupted(*params, **kwargs):
            # Overwrite a staged buffer, but omit the last status write.
            params[0].zero_()

        with patch("metalport.compiler.launch.pipeline", return_value=interrupted):
            with self.assertRaisesRegex(Unsupported, "Incomplete ordered grid"):
                op.launch((2, 3, 2), (3, 2, 4), (x, out))
        self.assertEqual(x.cpu().view(torch.float64).item(), 288.0)
        self.assertTrue(torch.equal(out.cpu().view(torch.float64), ref))

    def test_serialized_double_atomics(self):
        op = kernel(
            "double *x, double *old, int dest",
            "int i=blockIdx.x*blockDim.x+threadIdx.x; old[i]=atomicAdd(x+dest,0.125);",
        )
        assert op.ordered_grid
        x = torch.tensor([2.0], dtype=torch.float64).view(torch.int64).to("mps")
        out = torch.zeros(96, dtype=torch.int64, device="mps")
        op.launch((3,), (32,), (x, out, 0))
        self.assertEqual(x.cpu().view(torch.float64).item(), 14.0)
        ref = torch.arange(96, dtype=torch.float64) * 0.125 + 2.0
        self.assertTrue(torch.equal(out.cpu().view(torch.float64), ref))
        for dest, blocks in ((1, 3), (0, 3000)):
            with self.assertRaises(Unsupported):
                op.launch((blocks,), (32,), (x, out, dest))
            self.assertEqual(x.cpu().view(torch.float64).item(), 14.0)
            self.assertTrue(torch.equal(out.cpu().view(torch.float64), ref))
        mixed = kernel("double *x,double *y", "atomicAdd(x,2.);y[0]=x[0];")
        with self.assertRaises(Unsupported):
            mixed.launch((1,), (1,), (x, out))
        self.assertEqual(x.cpu().view(torch.float64).item(), 14.0)
        self.assertTrue(torch.equal(out.cpu().view(torch.float64), ref))

    def test_checked_narrowing(self):
        op = cuda("__global__ void f(double *x,float *y){*y=float(*x);}", "f")
        dst = torch.full((1,), -57.0, device="mps")
        for value in (
            1.0 + 2.0**-24, 1.0 + 3.0 * 2.0**-24, -0.0, -1e-23, 1e25,
            1.0e60, -1.0e60, 1.0e-64, -1.0e-64, 2.0**-150, -2.0**-149,
            float("inf"), -float("inf"),
        ):
            src = torch.tensor([value], dtype=torch.float64)
            op.launch((1,), (1,), (src.view(torch.int64).to("mps"), dst))
            self.assertTrue(
                torch.equal(dst.cpu().view(torch.int32), src.float().view(torch.int32))
            )
        for value in (float("nan"), -float("nan")):
            src = torch.tensor([value], dtype=torch.float64).view(torch.int64).to("mps")
            dst.fill_(-57.0)
            op.launch((1,), (1,), (src, dst))
            self.assertTrue(torch.isnan(dst.cpu()).item())

    def test_sqrt_binary64(self):
        op = kernel("double *x", "int i=blockIdx.x*256+threadIdx.x;x[i]=sqrt(x[i]);")
        rng = torch.Generator().manual_seed(47219)
        v = torch.randint(1 << 52, 0x7FF0000000000000, (65536,), generator=rng)
        v[:6] = torch.tensor(
            [0.0, -0.0, 1.0, 2.0, 4.0, 1e-200], dtype=torch.float64
        ).view(torch.int64)
        x = v.to("mps")
        op.launch((256,), (256,), (x,))
        self.assertTrue(
            torch.equal(x.cpu(), v.view(torch.float64).sqrt().view(torch.int64))
        )
        v[1] = torch.tensor(-1.0, dtype=torch.float64).view(torch.int64)
        bad = v.to("mps")
        with self.assertRaises(Unsupported):
            op.launch((256,), (256,), (bad,))
        self.assertTrue(torch.equal(bad.cpu(), v))

    def test_integer_widening(self):
        import numpy as np

        rng = np.random.default_rng(1035)
        words = rng.integers(0, 2**64, 65536, dtype=np.uint64)
        words[:9] = [
            0,
            1,
            2**53 - 1,
            2**53,
            2**53 + 1,
            2**63 - 1,
            2**63,
            2**63 + 1,
            2**64 - 1,
        ]
        for prefix, kind in (("unsigned ", np.uint64), ("", np.int64)):
            op = kernel(
                prefix + "long long *x, double *y",
                "int i=blockIdx.x*256+threadIdx.x;y[i]=double(x[i]);",
            )
            x = torch.from_numpy(words.view("i8")).to("mps")
            y = torch.zeros_like(x)
            op.launch((256,), (256,), (x, y))
            ref = torch.from_numpy(words.view(kind).astype("f8").view("i8"))
            self.assertTrue(torch.equal(y.cpu(), ref))
            op = kernel(
                "double *x," + prefix + "long long *y",
                "int i=blockIdx.x*256+threadIdx.x;y[i]=static_cast<"
                + prefix
                + "long long>(x[i]);x[i]*=2.;",
            )
            valid = words.view(kind).astype("f8") * 0.25
            op.launch((256,), (256,), (torch.from_numpy(valid.view("i8")).to("mps"), y))
            self.assertTrue(
                torch.equal(y.cpu(), torch.from_numpy(valid.astype(kind).view("i8")))
            )

    def test_double_extrema(self):
        op = kernel(
            "double *x,double a,double b",
            "int i=threadIdx.x;x[i]=fmin(b,fmax(x[i],a));",
        )
        v = torch.tensor([1e200, 1e-100, 1.0, 1.0 + 2**-45], dtype=torch.float64)
        x = v.view(torch.int64).to("mps")
        a, b = 1.0 - 2**-40, 1.0 + 2**-40
        op.launch((1,), (4,), (x, a, b))
        self.assertTrue(torch.equal(x.cpu(), v.clamp(a, b).view(torch.int64)))
        bad = torch.tensor([float("inf"), 1.0], dtype=torch.float64).view(torch.int64)
        x = bad.to("mps")
        with self.assertRaises(Unsupported):
            op.launch((1,), (2,), (x, a, b))
        self.assertTrue(torch.equal(bad, x.cpu()))

    def test_discarded_conversion(self):
        # An invalid conversion may only be masked on a proven dead path.
        op = kernel(
            "float*x,int*dst",
            "int i=threadIdx.x; float v=x[i]; bool use=v>0; int large=min(12,3+int(logf(v))); dst[i]=use ? large : 7;",
        )
        x = torch.tensor([0.0, -1.0, 1.0, 4.0, 1e8], device="mps")
        dst = torch.zeros(5, dtype=torch.int32, device="mps")
        op.launch((1,), (5,), (x, dst))
        self.assertEqual(dst.tolist(), [7, 7, 3, 4, 12])
        for code in (
            "dst[i]=use ? large : 7;",
            "dst[i]=use ? large : 7; dst[i+5]=large;",
        ):
            op = kernel(
                "float*x,int*dst",
                "int i=threadIdx.x; float v=x[i]; bool use=v>=0; int large=min(12,3+int(logf(v)));"
                + code,
            )
            old = torch.full((10,), -3, dtype=torch.int32, device="mps")
            with self.assertRaises(Unsupported):
                op.launch((1,), (5,), (x, old))
            self.assertEqual(old.tolist(), [-3] * 10)

    def test_char4_packet_copy(self):
        op = kernel(
            "signed char *x,signed char *y",
            "int i=threadIdx.x; ((char4*)y)[i]=((const char4*)x)[3-i];",
        )
        x = torch.arange(-10, 10, dtype=torch.int8, device="mps")
        y = torch.zeros_like(x)
        op.launch((1,), (4,), (x[:16], y[4:]))
        self.assertTrue(
            torch.equal(y[4:].cpu(), x[:16].cpu().reshape(-1, 4).flip(0).flatten())
        )
        for src in [x[1:17], x[:15], x[:12], y[4:]]:
            before = y.clone()
            with self.assertRaises(Unsupported):
                op.launch((1,), (4,), (src, y[4:]))
            self.assertTrue(torch.equal(before, y))

    def test_checked_rounding(self):
        rng = torch.Generator().manual_seed(7013)
        v = torch.randn(65536, generator=rng, dtype=torch.float64)
        v *= 2.0 ** torch.randint(
            -300, 301, (len(v),), generator=rng, dtype=torch.float64
        )
        v[:10] = torch.tensor(
            [
                -0.0,
                0.0,
                0.5,
                -0.5,
                1.5,
                -1.5,
                1.0 + 2.0**-52,
                -1.0 - 2.0**-52,
                2.0**52 - 0.5,
                -(2.0**52) + 0.5,
            ],
            dtype=v.dtype,
        )

        def nearest(x):
            mag = x.abs()
            return (mag.floor() + ((mag - mag.floor()) >= 0.5)).copysign(x)

        for fn, ref in (
            ("ceil", torch.ceil),
            ("floor", torch.floor),
            ("trunc", torch.trunc),
            ("round", nearest),
        ):
            op = kernel(
                "double *x", f"int i=blockIdx.x*256+threadIdx.x;x[i]={fn}(x[i]);"
            )
            x = v.view(torch.int64).to("mps")
            op.launch((256,), (256,), (x,))
            self.assertTrue(torch.equal(x.cpu(), ref(v).view(torch.int64)), fn)

    def test_binary64_classification(self):
        op = kernel(
            "double*x,int*y",
            "int i=threadIdx.x;y[i]=isinf(x[i])?1:isnan(x[i])?2:isfinite(x[i])?3:4;",
        )
        x = (
            torch.tensor(
                [1e280, -1e-120, -0.0, float("inf"), -float("inf"), float("nan")],
                dtype=torch.float64,
            )
            .view(torch.int64)
            .to("mps")
        )
        y = torch.zeros_like(x, dtype=torch.int32)
        op.launch((1,), (6,), (x, y))
        self.assertEqual(y.tolist(), [3, 3, 3, 1, 1, 2])

    def test_double_scratch(self):
        op = kernel(
            "double*x",
            "extern __shared__ double a[];int i=threadIdx.x;a[i]=x[i];__syncthreads();x[i]=a[31-i];",
        )
        expected = torch.arange(32, dtype=torch.float64) * 0.375
        x = expected.view(torch.int64).to("mps")
        op.launch((1,), (32,), (x,), shared_mem=256)
        with self.assertRaises(Unsupported):
            op.launch((1,), (32,), (x,), shared_mem=248)
        self.assertTrue(torch.equal(x.cpu(), expected.flip(0).view(torch.int64)))

    def test_shader_cache_ownership(self):
        import gc
        import weakref
        from dataclasses import replace
        from unittest.mock import patch

        from metalport.compiler import launch

        op = replace(
            kernel("int*x", "int i=threadIdx.x;x[i]+=1;"), source="// isolated test\n"
        )
        ref = weakref.ref(op)
        with patch.object(
            launch, "shader", side_effect=lambda source: object()
        ) as compile_shader:
            first = launch.pipeline(op, op.source)
            self.assertIs(first, launch.pipeline(op, op.source))
            other = launch.pipeline(op, "#define MP_TEMP_0\n" + op.source)
            self.assertIsNot(first, other)
            self.assertEqual(compile_shader.call_count, 2)
            self.assertIsNot(other, launch.pipeline(op, op.source))
        del op
        gc.collect()
        self.assertIsNone(ref())

    def test_optional_launch_does_not_mutate_cached_plan(self):
        op = kernel(
            "float*x,float*y,float*z", "int i=threadIdx.x;z[i]=x ? x[i] : y[i];"
        )
        a = torch.arange(16, dtype=torch.float32, device="mps")
        b = a + 5
        z = torch.zeros_like(a)
        for x, y, ref in [(a, None, a), (None, b, b), (a, b, a), (None, b, b)]:
            op.launch((1,), (16,), (x, y, z))
            self.assertTrue(torch.equal(z, ref))
        with self.assertRaises(Unsupported):
            op.launch((1,), (16,), (None, None, z))
        self.assertTrue(torch.equal(z, b))

    def test_snapshot_rejects_second_writer_and_cross_block_reuse(self):
        from metalport.compiler.frontend import from_llvm

        ir = r"""define ptx_kernel void @reduce(ptr addrspace(1) %x, ptr addrspace(1) %s, ptr addrspace(1) %t){
        %tid=call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
        %use=icmp ult i32 %tid,1
        %v=call i32 asm sideeffect "mov.u32 $0, $1;\0A\09@$3 ld.global.b32 { $0 }, [ $2 + 0 ];", "=r,r,l,b"(i32 0,ptr addrspace(1) %x,i1 true)
        %val=bitcast i32 %v to float
        %plus=fadd float %val, 1.0
        %bits=bitcast float %plus to i32
        call void @llvm.nvvm.barrier0()
        call void asm sideeffect "@$2 st.global.b32 [ $1 + 0 ], { $0 };", "r,l,b"(i32 %bits,ptr addrspace(1) %x,i1 %use)
        ret void
        }
        declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()
        declare void @llvm.nvvm.barrier0()"""
        x = torch.full((1,), 3.0, device="mps")
        op = from_llvm(ir, "reduce", triton_warps=1)
        self.assertEqual(op.snapshot_slots, (0,))
        op.launch((1,), (32,), (x,))
        self.assertEqual(x.item(), 4.0)
        dup = from_llvm(
            ir.replace("ult i32 %tid,1", "ult i32 %tid,2"), "reduce", triton_warps=1
        )
        for kernel_, blocks in ((dup, 1), (op, 2)):
            with self.assertRaisesRegex(Unsupported, "overlapping writes"):
                kernel_.launch((blocks,), (32,), (x,))
            self.assertEqual(x.item(), 4.0)
        no_sync = from_llvm(
            ir.replace("call void @llvm.nvvm.barrier0()", ""), "reduce", triton_warps=1
        )
        self.assertFalse(no_sync.snapshot_slots)
        with self.assertRaises(Unsupported):
            no_sync.launch((1,), (32,), (x,))
        self.assertEqual(x.item(), 4.0)

        # Global thread zero may be the only writer even in a
        # replicated multi-warp layout. A lane mask is insufficient.
        warp = ir.replace(
            "%use=icmp ult i32 %tid,1", "%id=and i32 %tid,127\n %use=icmp eq i32 %id,0"
        )
        warp = warp.replace(
            "call void @llvm.nvvm.barrier0()",
            "%r=call i32 @llvm.nvvm.shfl.sync.bfly.i32(i32 -1,i32 %bits,i32 1,i32 31)",
        )
        warp = (
            warp.replace("(i32 %bits,ptr", "(i32 %r,ptr")
            + "\ndeclare i32 @llvm.nvvm.shfl.sync.bfly.i32(i32,i32,i32,i32)"
        )
        once = from_llvm(warp, "reduce", triton_warps=4)
        self.assertEqual(once.snapshot_slots, (0,))
        once.launch((1,), (128,), (x,))
        self.assertEqual(x.item(), 5.0)
        for mask in (31, 63):
            multiple = from_llvm(
                warp.replace("%tid,127", f"%tid,{mask}"), "reduce", triton_warps=4
            )
            self.assertFalse(multiple.snapshot_slots)
            with self.assertRaises(Unsupported):
                multiple.launch((1,), (128,), (x,))
            self.assertEqual(x.item(), 5.0)

    @staticmethod
    def float_unary_ir(name, extra="", types=""):
        return (
            r"""define ptx_kernel void @add(ptr addrspace(1) %x, ptr addrspace(1) %y,
        ptr addrspace(1) %s, ptr addrspace(1) %t){
        %idx=call i32 @llvm.nvvm.read.ptx.sreg.tid.x()
        %a=getelementptr i32, ptr addrspace(1) %x,i32 %idx
        %b=getelementptr i32, ptr addrspace(1) %y,i32 %idx
        %v=call i32 asm sideeffect "mov.u32 $0, 0x0;\0A\09ld.global.b32 { $0 }, [ $1 + 0 ];", "=r,l"(ptr addrspace(1) %a)
        %x0=bitcast i32 %v to float
        %val=call float @INTR(float %x0EXTRA)
        %bits=bitcast float %val to i32
        call void asm sideeffect "st.global.b32 [ $1 + 0 ], { $0 };", "r,l"(i32 %bits,ptr addrspace(1) %b)
        ret void
        }
        declare float @INTR(floatTYPES)
        declare i32 @llvm.nvvm.read.ptx.sreg.tid.x()""".replace("INTR", name)
            .replace("EXTRA", extra)
            .replace("TYPES", types)
        )

    def test_nvvm_round_ties_to_even(self):
        from metalport.compiler.frontend import from_llvm

        x = torch.arange(-15.5, 16.0, dtype=torch.float32)
        y = torch.zeros_like(x, dtype=torch.int32, device="mps")
        for name, expected in [
            ("llvm.nvvm.round.f", x.round()),
            ("llvm.nvvm.trunc.f", x.trunc()),
        ]:
            with self.subTest(name=name):
                op = from_llvm(self.float_unary_ir(name), "add", triton_warps=1)
                op.launch((1,), (32,), (x.view(torch.int32).to("mps"), y))
                self.assertTrue(torch.equal(y.cpu(), expected.view(torch.int32)))

    def test_add_round_toward_zero(self):
        from metalport.compiler.frontend import from_llvm

        ir = self.float_unary_ir("llvm.nvvm.add.rz.f", ",float 1.0", ",float")
        x = torch.tensor(
            [0.0, -1.0, 3 * 2.0**-25, -(2.0**-27), 2.0**27, -(2.0**27), 1.0, -0.5]
        ).repeat(4)
        exact = x.double() + 1.0
        nearest = exact.float()
        gold = torch.where(
            nearest.double().abs() > exact.abs(),
            torch.nextafter(nearest, torch.zeros_like(nearest)),
            nearest,
        )
        y = torch.zeros_like(x, dtype=torch.int32, device="mps")
        op = from_llvm(ir, "add", triton_warps=1)
        op.launch((1,), (32,), (x.view(torch.int32).to("mps"), y))
        self.assertTrue(torch.equal(y.cpu().view(torch.float32), gold))

    def test_narrow_signedness(self):
        import metalport
        from metalport import cupy_ops as cp
        from metalport.compiler import use_compiler

        with use_compiler(), metalport.enable("mps"):
            op = cp.RawKernel(
                'extern "C" __global__ void narrow(signed char a, unsigned char b, short c, unsigned short d, int *out){out[0]=a;out[1]=b;out[2]=c;out[3]=d;}',
                "narrow",
            )
            good = [-128, 255, -32768, 65535]
            buf = cp.zeros(4, dtype=cp.int32)
            op((1,), (1,), (*good, buf))
            self.assertEqual(buf.get().tolist(), good)
            for slot, bad in enumerate([128, -1, 32768, -1]):
                values = good.copy()
                values[slot] = bad
                with self.assertRaises(Unsupported):
                    op((1,), (1,), (*values, buf))
                self.assertEqual(buf.get().tolist(), good)

    def test_unsigned_buffers(self):
        import numpy as np

        import metalport
        from metalport import cupy_ops as cp
        from metalport.compiler import use_compiler

        with use_compiler(), metalport.enable("mps"):
            for dt, word in [
                (np.uint32, "unsigned"),
                (np.uint64, "unsigned long long"),
            ]:
                with self.subTest(dtype=dt):
                    high = np.iinfo(dt).max
                    data = np.array(
                        [0, 1, high, high - 1, high // 2, high // 2 + 1], dtype=dt
                    )
                    source = 'extern "C" __global__ void flip(T *x,T mask,T *y){int i=threadIdx.x;y[i]=x[i]^mask;}'
                    op = cp.RawKernel(source.replace("T", word), "flip")
                    inp = cp.asarray(data)
                    out = cp.full_like(inp, high)
                    np.testing.assert_array_equal(out.get(), np.full_like(data, high))
                    np.testing.assert_array_equal(inp.sum().get(), data.sum())
                    op((1,), (len(data),), (inp, dt(high), out))
                    np.testing.assert_array_equal(inp.get(), data)
                    np.testing.assert_array_equal(out.get(), data ^ dt(high))
                    with self.assertRaises(Unsupported):
                        cp.full_like(inp, high + 1)

    def test_cupy_views_and_reductions(self):
        import numpy as np

        import metalport
        from metalport import cupy_ops as cp
        from metalport.compiler import use_compiler

        with use_compiler(), metalport.enable("mps"):
            with cp.cuda.Device() as device:
                self.assertEqual(device.use().id, 0)
            self.assertIs(cp.cuda.Stream.null, cp.cuda.get_current_stream())
            with self.assertRaises(Unsupported):
                cp.cuda.Device(1)
            data = np.array([1.0, 3.0, 1.0, -2.0, 8.0, 3.0], dtype="f")
            x = cp.asarray(data)
            idx = x.argsort()
            np.testing.assert_array_equal(idx.get(), data.argsort(kind="stable"))
            np.testing.assert_array_equal(x[idx[::-1]].get(), np.sort(data)[::-1])
            np.testing.assert_array_equal(x[np.array([-1, 0])].get(), [3.0, 1.0])
            np.testing.assert_array_equal(x.sum().get(), data.sum())
            self.assertIs(x.astype(cp.float32, copy=False), x)
            self.assertIsNot(x.astype(cp.float32), x)
            for bad in [[6], [-7], [2**32 - 1]]:
                with self.assertRaises(Unsupported):
                    x[np.array(bad)]
            for fn in [
                lambda: cp.pad(x, (-1, 1)),
                lambda: x.mean(axis=(0, -1)),
                lambda: cp.max(x, axis=2),
                lambda: cp.full(1, 2.0, dtype=np.float64),
                lambda: x.astype(cp.int32, casting="safe"),
            ]:
                with self.assertRaises(Unsupported):
                    fn()
            np.testing.assert_array_equal(x.get(), data)
