"""Preserve the original CUDA block when a generic Metal pipeline is too small."""
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from metalport.compiler.launch import fit_threadgroup
from metalport.runtime import Unsupported


SOURCE = """#include <metal_stdlib>
using namespace metal;
kernel void mp_run(device uint *out, uint3 lane [[thread_position_in_threadgroup]],
                   uint3 dims [[threads_per_threadgroup]]) {
    out[lane.x + dims.x * lane.y] = lane.x + 100u * lane.y;
}"""


class ThreadgroupBudget(unittest.TestCase):
    @patch("metalport.compiler.launch.shader")
    def test_no_recompile_for_compatible_or_unknown_limit(self, compile_shader):
        for op in (SimpleNamespace(max_threads_per_threadgroup=512), object()):
            self.assertIs(fit_threadgroup(op, SOURCE, (32, 16, 1)), op)
        compile_shader.assert_not_called()

    @patch("metalport.compiler.launch.shader")
    def test_budget_uses_all_dimensions(self, compile_shader):
        op = SimpleNamespace(max_threads_per_threadgroup=384)
        variant = SimpleNamespace(max_threads_per_threadgroup=512)
        compile_shader.return_value = variant
        self.assertIs(fit_threadgroup(op, SOURCE, (16, 8, 4)), variant)
        compile_shader.assert_called_once_with(SOURCE.replace(
            "kernel void", "[[max_total_threads_per_threadgroup(512)]] kernel void"
        ))
        self.assertIs(fit_threadgroup(op, SOURCE, (16, 8, 2)), op)

    @patch("metalport.compiler.launch.shader")
    def test_unavailable_budget_fails_before_dispatch(self, compile_shader):
        op = SimpleNamespace(max_threads_per_threadgroup=768)
        compile_shader.return_value = op
        with self.assertRaisesRegex(Unsupported, "pipeline limit"):
            fit_threadgroup(op, SOURCE, (32, 32, 1))
        with self.assertRaisesRegex(Unsupported, "entry point"):
            fit_threadgroup(op, SOURCE + SOURCE, (32, 32, 1))
        self.assertEqual(compile_shader.call_count, 1)

    @unittest.skipUnless(torch.backends.mps.is_available(), "MPS")
    def test_metal_preserves_xy(self):
        op = SimpleNamespace(max_threads_per_threadgroup=128)
        kernel = fit_threadgroup(op, SOURCE, (32, 16, 1))
        out = torch.full((512,), -1, dtype=torch.int32, device="mps")
        kernel(out, threads=(32, 16, 1), group_size=(32, 16, 1))
        expected = [x + 100 * y for y in range(16) for x in range(32)]
        self.assertEqual(out.tolist(), expected)
