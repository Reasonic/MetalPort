"""Check row and reduction equivalence independently of device timing."""

import ctypes
from hashlib import sha256
import math
import os
from pathlib import Path
import random
from struct import pack
import unittest

from validation.gguf import build_rms_once as trial


def f32(value):
    return ctypes.c_float(value).value


def simd_sum(lanes):
    # Same binary tree on both sides. Device parity still requires a GPU check.
    for gap in (16, 8, 4, 2, 1):
        lanes = [f32(lanes[i] + lanes[i + gap]) for i in range(gap)]
    return lanes[0]


def dot(v):
    x = 0.0
    for value in v:
        x = f32(x + f32(value * value))
    return x


class RmsOnce(unittest.TestCase):
    def test_reduction_and_strides(self):
        rng = random.Random(21)
        for pitch in (128, 8192, 12288):
            memory = [f32(rng.uniform(-4, 4)) for _ in range(2 * pitch + 128)]
            for row in range(3):
                base = row * pitch
                if row == 0:
                    memory[:128] = [0.0] * 128
                lanes = [memory[base + 4 * i : base + 4 * i + 4] for i in range(32)]
                partials = [0.0] * 32
                partials[0] = simd_sum(
                    [dot(memory[base + i : base + i + 4]) for i in range(0, 128, 4)]
                )
                local = simd_sum([dot(v) for v in lanes])
                for eps in (1e-6, 1e-6 / 128):
                    factor = f32(1 / math.sqrt(f32(simd_sum(partials) / 128 + eps)))
                    fused = f32(
                        1 / math.sqrt(f32(simd_sum([local] + [0.0] * 31) / 128 + eps))
                    )
                    for i in range(128):
                        y = f32(memory[base + i] * factor)
                        z = f32(lanes[i // 4][i % 4] * fused)
                        gain = f32(rng.random())
                        for gamma, bias in (
                            (1.0, 0.0),
                            (f32(1 / math.sqrt(128)), 0.0),
                            (gain, 0.0),
                            (gain, 0.625),
                        ):
                            self.assertEqual(
                                pack("=f", y * gamma + bias),
                                pack("=f", z * gamma + bias),
                            )

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned b13044")
    def test_pinned_scope(self):
        folder = Path(os.environ["MP_TEST_METAL_SRC"])
        raw = {}
        for name, digest in trial.HASHES.items():
            data = (folder / name).read_bytes()
            self.assertEqual(sha256(data).hexdigest(), digest)
            raw[name] = data.decode()
        base = trial.build_proof.patch_sources(raw, "control")
        self.assertEqual(trial.patch_sources(raw, "control"), base)
        src = trial.patch_sources(raw, "rmsOnce")
        self.assertEqual(
            {k for k in base if base[k] != src[k]}, {trial.NORM, trial.HOST}
        )
        self.assertEqual(src[trial.HOST].replace(trial.TRACE, ""), base[trial.HOST])
        old = base[trial.NORM]
        start = old.index(trial.KERNEL)
        kernel = old[start : old.index("\n}", start)]
        fast = trial.fast_path(kernel)
        self.assertEqual(fast.count("simd_sum("), 2)
        self.assertEqual(fast.count("x[i00]"), 1)
        self.assertNotIn("threadgroup_barrier", fast)
        self.assertIn("tiisg == 0 ? sumf : 0.0f;", fast)
        self.assertIn("if (FC_norm_use_scale)", fast)
        self.assertIn("groups == 1 && ntg.x == 32", trial.CHECK)
        self.assertIn(
            "args.ne00 == 128 && args.ne00_t == 32 && args.nef2[0] >= 256", trial.CHECK
        )
        reverted = (
            src[trial.NORM]
            .replace(fast, "")
            .replace(trial.CHECK, trial.CLEAR)
            .replace(trial.WIDTH, "")
        )
        self.assertEqual(reverted, old)
        with self.assertRaises(ValueError):
            trial.fast_path(kernel.replace("if (FC_norm_use_scale)", "if (other)"))

    def test_bad_mode(self):
        with self.assertRaises(ValueError):
            trial.patch_sources({}, "wrong")
