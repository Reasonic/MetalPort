"""Gaussian score lowering, mixed derivatives and guarded dynamic inference."""

import unittest

import torch
from torch.export import Dim
from torch.nn import functional as F

from benchmarks.field.gradients import GAUSSIAN, check, config, score
from metalport.compiler import compile_attention
from metalport.compiler.score_unary import _ERF, helpers
from metalport.runtime import Unsupported
from metalport.graph import capture_dynamic


class GaussianScores(unittest.TestCase):
    def test_erf_mode_is_explicit(self):
        f = score("erf")
        code = compile_attention(f).args[0]
        self.assertEqual(code, compile_attention(f, erf_mode="precise").args[0])
        self.assertIn(_ERF, code)
        arm = compile_attention(f, erf_mode="torch_arm").args[0]
        self.assertNotEqual(arm, code)
        self.assertEqual(arm.count("inline float mp_erf("), 1)
        self.assertEqual(
            compile_attention(erf_mode="torch_arm").args[0], compile_attention().args[0]
        )
        for bad in (None, True, "arm", "float64", []):
            with self.assertRaisesRegex(Unsupported, "erf_mode"):
                compile_attention(f, erf_mode=bad)

    def test_shared_helper_and_curvature(self):
        def transform(s, b, h, i, j):
            return F.gelu(s) + torch.erf(s) * s.erfc()

        forward, _, _, dual = compile_attention(transform).args
        self.assertEqual(forward.count("inline float mp_erf("), 1)
        self.assertIn("MP_HAS_CURVATURE", dual)
        self.assertNotIn("mp_erf(", compile_attention().args[0])
        for mode in GAUSSIAN:
            self.assertIn("mp_erf(", compile_attention(score(mode)).args[0])


@unittest.skipUnless(torch.backends.mps.is_available(), "requires MPS")
class GaussianMetal(unittest.TestCase):
    def evaluate(self, x, helper):
        library = torch.mps.compile_shader(
            "#include <metal_stdlib>\nusing namespace metal;\n#pragma METAL fp math_mode(safe)\n"
            + helper
            + """
kernel void evaluate(device const float *x, device float *y, device float *z,
                     uint i [[thread_position_in_grid]]) {
    y[i] = mp_erf(x[i], false);
    z[i] = mp_erf(x[i], true);
}
"""
        )
        src = x.to("mps")
        y, z = torch.empty_like(src), torch.empty_like(src)
        library.evaluate(src, y, z, threads=x.numel())
        return y.cpu(), z.cpu()

    def test_central_and_tail_error(self):
        x = torch.linspace(-9, 9, 180001)
        y, z = self.evaluate(x, _ERF)
        arm, comp = self.evaluate(x, helpers(["mp_erf("], erf_mode="torch_arm")[0])
        central = x.abs() < 1
        self.assertTrue(torch.equal(arm[central], y[central]))
        self.assertTrue(torch.equal(comp, z))
        for target, actual in [
            (x.double().erf(), y),
            (x.double().erfc(), z),
            (x.double().erf(), arm),
        ]:
            delta = (actual.double() - target).abs()
            self.assertLess(float(delta.max()), 2.5e-7)
            self.assertLess(float((delta / target.abs().clamp_min(1e-38)).max()), 6e-6)

    def test_peak_ties(self):
        for seed in (28601129, 28601501, 28601761, 28601961, 31804317, 31807909):
            for mode in ("precise", "torch_arm"):
                with self.subTest(seed=seed, mode=mode):
                    cfg = dict(
                        config(seed),
                        mode="erf",
                        second=True,
                        peak=True,
                        erf_mode=mode,
                        precise_gaussian=mode == "precise",
                    )
                    check(cfg, seed, precise_scores=True)

    def test_gradient_and_curvature(self):
        for index, mode in enumerate(GAUSSIAN):
            seed = 28503000 + index
            cfg = config(seed)
            cfg.update(
                mode=mode,
                dtype="float32",
                second=True,
                peak=True,
                aux=True,
                bias="matrix",
                m=13,
                n=129,
                d=64,
                dv=32,
                strided=True,
            )
            with self.subTest(mode=mode):
                check(cfg, seed, precise_scores=True)

    @torch.inference_mode()
    def test_export_with_default_gelu(self):
        class Scores(torch.nn.Module):
            def forward(self, q, k, v):
                s = (q @ k.transpose(-1, -2)) * 0.25
                return (F.gelu(s) + 0.125 * s.erf()).softmax(-1) @ v

        def inputs(n):
            rng = torch.Generator().manual_seed(147 + n)
            return tuple(
                torch.randn(2, 2, m, 16, generator=rng).to("mps") for m in (n, 23, 23)
            )

        net = Scores().eval()
        graph = capture_dynamic(
            net,
            inputs(5),
            ({2: Dim("queries", min=2, max=17)}, {}, {}),
            fuse_attention=True,
        )
        self.assertEqual(graph.fusions, 1)
        for n in (2, 9, 17):
            args = inputs(n)
            expected = net(*(x.cpu() for x in args))
            torch.testing.assert_close(
                graph.replay(*args).cpu(), expected, atol=6e-6, rtol=4e-5
            )
