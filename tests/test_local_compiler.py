"""Check project linkage, caller-owned storage and mutation-safe tuning."""

from pathlib import Path
from tempfile import TemporaryDirectory
from types import SimpleNamespace
import gc
import weakref
import unittest
import torch
import metalport
from metalport.compiler import use_compiler
from metalport.compiler.extension import resolve
from metalport.compiler.project import resolve_project
from metalport.compiler.tune import Autotuner
from metalport.runtime import Unsupported
from validation.round122.host import HOST, CPP, DEVICE

FIX = Path(__file__).resolve().parents[1] / "validation/round144/stateful"
DATA = "extern __constant__ const float bias;"
BODY = DATA + "\n" + DEVICE.replace("-.125f", "+bias")
CONST = DATA[:-1] + " = .25f;"


class Link(unittest.TestCase):
    def test_reject(self):
        for parts in (
            (HOST, BODY),
            (HOST, BODY, CONST, CONST),
            (HOST, BODY, CONST.replace("float", "int").replace(".25f", "1")),
            (
                HOST.replace("__device__", 'extern "C" __device__'),
                'extern "C" ' + DEVICE.replace("float x", "int x"),
            ),
        ):
            with self.subTest(parts=parts), self.assertRaises(Unsupported):
                resolve(CPP, list(parts), ["apply"], {})


@unittest.skipUnless(torch.backends.mps.is_available(), "MPS")
class Local(unittest.TestCase):
    @torch.inference_mode()
    def test_generated(self):
        with (
            TemporaryDirectory() as name,
            use_compiler(),
            metalport.enable("mps", root=Path(name)),
        ):
            root = Path(name)
            for source in ("bindings.cpp", "operators.cu"):
                (root / source).write_text(
                    (FIX / source).read_text().replace("bias(b)", "bias(b.clone())")
                )
            (root / "config.inc").write_text(
                "#pragma once\n#define MP_GAIN(x) ((x) * MP_VALUE)\n"
            )
            (root / "outer.cuh").write_text(
                '#include "config.inc"\n#define MP_SCALE(x) MP_GAIN(x)\n'
            )
            cu = root / "operators.cu"
            cu.write_text(
                '#include "outer.cuh"\n'
                + "__device__ float scale(float x){return MP_SCALE(x); }\n"
                + "__device__ float scale(int x){return -100.f;}\n"
                + cu.read_text().replace("*gain+", "*scale(gain)+")
            )
            lib = resolve_project(
                [root / "bindings.cpp", cu], {"extra_cuda_cflags": ["-DMP_VALUE=2"]}
            )
            self.assertEqual(set(vars(lib)), {"Projection", "Roll", "rotate"})
            x = torch.arange(17, device="mps", dtype=torch.float32)
            for i in range(4):
                storage = x.repeat(2)
                b = storage[1:18]
                ref = b.clone()

                source_id = id(b)

                class Owners(torch.overrides.TorchFunctionMode):
                    def __torch_function__(self, fn, types, args=(), kwargs=None):
                        value = fn(*args, **(kwargs or {}))
                        if fn.__name__ == "clone" and id(args[0]) == source_id:
                            self.ref = weakref.ref(value)
                        return value

                with Owners() as tracked:
                    projection = lib.Projection(b, 1.0)
                self.assertIsNotNone(tracked.ref())
                with self.assertRaises(Unsupported):
                    lib.Projection(b, 1)
                with self.assertRaises(Unsupported):
                    lib.Projection(b, float("nan"))
                storage.zero_()
                view = projection.affine(x)[1:]
                owner = weakref.ref(b)
                del projection, b, storage
                gc.collect()
                self.assertIsNone(owner())
                self.assertIsNone(tracked.ref())
                torch.testing.assert_close(view.cpu(), (2 * x + ref)[1:].cpu())
            with self.assertRaises(Unsupported):
                resolve_project([root / "bindings.cpp", cu], {})

    @torch.inference_mode()
    def test_link(self):
        with use_compiler(), metalport.enable("mps"):
            x = torch.arange(39, device="mps", dtype=torch.float32)
            for units in ([HOST, BODY, CONST], [CONST, BODY, HOST]):
                lib = resolve(CPP, units, ["apply"], {})
                torch.testing.assert_close(lib.apply(x).cpu(), x.cpu() ** 2 + 0.25)

    @torch.inference_mode()
    def test_pitched(self):
        sig = "torch::Tensor update(torch::Tensor out, at::optional<torch::Tensor> aux)"
        body = (
            sig
            + """{
   out.fill_(2.f);
   TORCH_CHECK(out.stride(0)==9);
   return out;
  }"""
        )
        with use_compiler(), metalport.enable("mps"):
            lib = resolve(sig + ";", [HOST + body, DEVICE], ["update"], {})
            buf = torch.zeros(6, 9, device="mps")
            out = buf[1:5, 2:7]
            self.assertIs(lib.update(out, None), out)
            expected = torch.zeros(6, 9)
            expected[1:5, 2:7] = 2
            self.assertTrue(torch.equal(buf.cpu(), expected))
            for view, aux in [
                (out, buf),
                (buf[:, :3].T, None),
                (buf.view(-1)[:12].view(2, 6), None),
                (buf[:1].expand(4, 9), None),
            ]:
                with self.assertRaises(Unsupported):
                    lib.update(view, aux)
                self.assertTrue(torch.equal(buf.cpu(), expected))

    @torch.inference_mode()
    def test_reset(self):
        seen = []

        class Fake:
            def geometry(self, grid, args, opts):
                if opts["block"] == 0:
                    raise Unsupported("geometry")
                return (opts["block"],)

            def prepare(self, shape, args, opts):
                return self, shape, dict(x=args[0])

            constants = ()

            def __getitem__(self, shape):
                return lambda x, **kwargs: x.add_(2)

            def launch(self, grid, block, args, full):
                seen.append(args[0].cpu().clone())
                args[0].add_(2)

        jit = Fake()
        jit.kernel = SimpleNamespace(
            parameters=[("inout", None)], warps=1, launch=jit.launch
        )
        tuner = Autotuner(jit, [{"block": n} for n in (0, 1, 2)])
        x = torch.zeros(7, device="mps")
        with use_compiler(), metalport.enable("mps"):
            for i in range(2):
                tuner[(1,)](x)
                self.assertTrue(torch.equal(x.cpu(), torch.full((7,), 2.0 * (i + 1))))
        self.assertEqual(len(seen), 8)
        self.assertTrue(all(not t.any() for t in seen))


class SurveyRegression(unittest.TestCase):
    def test_target_specific_symbol_version(self):
        from metalport.compiler.extension import unit
        from metalport.compiler.frontend import clang

        # Linux symbol versioning from a platform-guarded project header is
        # deliberately outside the supported host ABI.
        with self.assertRaisesRegex(Unsupported, "Preprocessor directives"):
            clang(
                unit(
                    '#if defined(__linux__) && defined(__x86_64__)\n__asm__(".symver example,example@VERSION");\n#endif\n'
                    + DEVICE
                )
            )


class FactoryRegression(unittest.TestCase):
    def test_optional_cuda_module(self):
        from metalport.compiler.project import declaration

        with TemporaryDirectory() as d:
            script = Path(d) / "setup.py"
            (script.parent / "kernels.cu").touch()
            src = """from torch.utils import cpp_extension
from subprocess import call, DEVNULL
from setuptools import setup
def check_tool():
 try:
  call(["nvcc"], stdout=DEVNULL, stderr=DEVNULL)
  return True
 except FileNotFoundError:
  return False
def modules():
 exts=[cpp_extension.CppExtension("local_cpu",sources=["cpu.cpp"])]
 if check_tool():
  exts.append(cpp_extension.CUDAExtension("local_gpu",sources=["kernels.cu"]))
 return exts
setup(ext_modules=modules())
"""
            script.write_text(src)
            self.assertEqual(
                declaration(script, "local_gpu")["sources"], ["kernels.cu"]
            )
            for before, after in [
                ("nvcc", "other"),
                ("kernels.cu", "../escape.cu"),
                ("local_cpu", "local_gpu"),
            ]:
                script.write_text(src.replace(before, after))
                with self.assertRaises(Unsupported):
                    declaration(script, "local_gpu")

    def test_no_routing_to_an_unregistered_callable(self):
        from metalport.placement import extension_dispatch

        device = torch.device("mps")
        fn = lambda: 1
        with self.assertRaises(KeyError):
            extension_dispatch({"cuda": fn}, device)
        self.assertIs(extension_dispatch({"mps": fn, "cuda": None}, device), fn)
