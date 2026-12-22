"""Regression guards for shared-prefix verification and prompt tiles."""

from copy import deepcopy
from unittest import TestCase
from validation.gguf.engine_reuse import compare
from validation.gguf.build_gate_tiles import apply
from validation.gguf.build_engine import build


class CachedVerification(TestCase):
    def test_fresh_and_cached_work_must_agree(self):
        reference = dict(
            input_ids=[1, 2],
            tokens=[3, 4],
            scores_sha256="full",
            text="ok",
            finish_reason="length",
            stats=dict(prompt_ends=[1, 2]),
        )
        warm = dict(
            reference,
            stats=dict(
                predictor="lookup",
                prompt_ends=[1, 2],
                cache_bytes=1024,
                cache_n=1,
                fresh_n=1,
                prompt_tps=None,
            ),
        )

        def check(r):
            return compare(r, reference, 1, hit=True, mode="lookup")

        self.assertEqual(check(warm)["cache_n"], 1)
        for k, v in [
            ("input_ids", [1, 3]),
            ("scores_sha256", "drift"),
            ("tokens", [4]),
            ("text", ""),
            ("finish_reason", "stop"),
        ]:
            with self.assertRaises(ValueError):
                check(dict(warm, **{k: v}))
        for k, v in [
            ("cache_n", 0),
            ("cache_bytes", 2 << 20),
            ("fresh_n", 0),
            ("prompt_tps", 20),
            ("prompt_ends", [2]),
            ("predictor", "direct"),
        ]:
            copy = deepcopy(warm)
            copy["stats"][k] = v
            with self.assertRaises(ValueError):
                check(copy)

    def test_projection_tile_coverage(self):
        with self.assertRaises(ValueError):
            apply({}, "unknown")
        with self.assertRaises(ValueError):
            build(None, None, None, gate_step=64)
        for step, buffers in ((32, 2), (64, 1), (64, 2), (128, 1)):
            positions = [
                step * (lane // 2) + 32 * i + 16 * (lane % 2)
                for lane in range(128)
                for i in range(step // 32)
            ]
            self.assertEqual(sorted(positions), list(range(0, 64 * step, 16)))
            self.assertLessEqual(buffers * 64 * step * 2, 16384)
            for k in range(0, 1024, step):
                self.assertLess((k // 16) % 16 + 2 * (step // 32 - 1) + 1, 16)
