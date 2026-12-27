"""CPU coverage checks for the compact expert dispatch permutation."""

from hashlib import sha256
from itertools import product, groupby
import os
from pathlib import Path
import unittest

from validation.gguf import build_expert_locality as trial
from validation.gguf import build_expert_pipeline, build_expert_bands


def coordinates(owners, x, y, n, k=2048, experts=256, tile_width=64):
    live = len(owners)
    if x >= live:
        return None
    panels = n // 32
    if not (
        tile_width == 64
        and experts > 1
        and k >= 512
        and k % 256 == 0
        and n >= 64
        and n % 32 == 0
        and live > 1
        and 3 * live < 2**32
        and live * panels < 2**32
    ):
        return x, y
    ordinal = y * live + x
    pivot = ordinal // panels
    page = pivot & ~63
    lo, hi = pivot, pivot + 1
    while lo > page and owners[lo - 1] == owners[pivot]:
        lo -= 1
    while hi < min(live, page + 64) and owners[hi] == owners[pivot]:
        hi += 1
    panel, row = divmod(ordinal - lo * panels, hi - lo)
    return lo + row, panel


class ExpertLocality(unittest.TestCase):
    def test_ragged_and_hot_runs(self):
        for counts in (
            [],
            [0, 1],
            [0, 64, 65, 0, 129],
            [63 * 64, 193, 1],
            [7, 8193, 0, 2],
            [64] * 256,
            [4 * 2048] + [32] * 255,
            [4 * 2044] + [32] * 255,
        ):
            owners = [
                i for i, count in enumerate(counts) for _ in range((count + 63) // 64)
            ]
            live = len(owners)
            for panels in (2, 3, 16):
                actual = []
                for y, x in product(range(panels), range(live + 9)):
                    output = coordinates(owners, x, y, panels * 32)
                    if x >= live:
                        self.assertIsNone(output)
                    else:
                        actual.append(output)
                self.assertEqual(
                    sorted(actual), list(product(range(live), range(panels)))
                )
                # Independent oracle: emit a whole expert's weight panel at a
                # time, retaining descriptor order within each panel.
                expected = []
                for _, run in groupby(range(live), key=lambda i: (i // 64, owners[i])):
                    block = list(run)
                    expected.extend((i, p) for p in range(panels) for i in block)
                self.assertEqual(actual, expected)

    def test_fallback(self):
        for config in (
            dict(n=32),
            dict(n=95),
            dict(n=512, k=513),
            dict(n=512, k=256),
            dict(n=512, experts=1),
            dict(n=512, tile_width=32),
        ):
            self.assertEqual(coordinates([0, 1, 1, 2], 2, 0, **config), (2, 0))
        self.assertEqual(coordinates(range(2**30), 1, 1, 512), (1, 1))
        self.assertEqual(coordinates(range(2**31), 1, 1, 64), (1, 1))
        with self.assertRaises(ValueError):
            trial.patch_sources({}, "other")
        with self.assertRaises(ValueError):
            trial.transform("kernel void wrong() {}")

    @unittest.skipUnless(os.getenv("MP_TEST_METAL_SRC"), "requires pinned b13044")
    def test_pinned_dispatch_and_arithmetic(self):
        raw = {}
        for name, digest in trial.HASHES.items():
            data = (Path(os.environ["MP_TEST_METAL_SRC"]) / name).read_bytes()
            self.assertEqual(sha256(data).hexdigest(), digest)
            raw[name] = data.decode()
        for old, mode in (
            (build_expert_pipeline, "swapgrid"),
            (build_expert_bands, "routes4cols4"),
        ):
            old_shader = old.patch_sources(raw, mode)[trial.MATMUL]
            self.assertIn("kernel void kernel_mp_expert_pair(", old_shader)
            self.assertNotIn(trial.KERNEL, old_shader)
        base = trial.patch_sources(raw, "control")
        self.assertEqual(base, trial.build_proof.patch_sources(raw, "control"))
        trial_src = trial.patch_sources(raw, "expertLocality")
        self.assertEqual([k for k in base if trial_src[k] != base[k]], [trial.MATMUL])
        shader = trial_src[trial.MATMUL]
        host = trial_src["ggml-metal-ops.cpp"]
        self.assertIn('next_down ? "kernel_mp_compact_glu"', host)
        self.assertIn("enc, max_tiles, (ne01+31)/32, 1, 128, 1, 1", host)
        self.assertIn("descriptors[base] = lane;", trial_src["kernels/mul_mm.metal"])
        self.assertEqual(shader.count(trial.LOCALITY), 1)
        self.assertLess(shader.index(trial.KERNEL), shader.index(trial.LOCALITY))
        self.assertEqual(
            shader.replace(trial.LOCALITY, trial.ORIGINAL).replace(
                "const int first = out_tile*32;", "const int first = tgpig.y*32;"
            ),
            base[trial.MATMUL],
        )
        with self.assertRaises(ValueError):
            trial.transform(shader)
