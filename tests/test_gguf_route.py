"""Verify Metal route coverage, including duplicates, ignored slots, and strides."""

from collections import Counter
import random
import unittest

import torch

from validation.gguf.build_moe import route_source


@unittest.skipUnless(torch.backends.mps.is_available(), "Metal required")
class RouteTest(unittest.TestCase):
    def test_rows(self):
        rng = random.Random(45)
        for mode, width in (("hist", 32), ("scan", 32), ("half", 16), ("wide", 64)):
            source = (
                """
            #include <metal_stdlib>
            using namespace metal;
            struct Args { uint ne21, nb21; };
            kernel void route(device const char *src2, device char *htpe,
                              device char *hids, device const uint *shape,
                              uint tpitg [[thread_position_in_threadgroup]]) {
                threadgroup uint shmem[2048];
                const uint FC_mul_mm_id_map0_ne02 = shape[0];
                const uint ne20 = shape[1];
                const Args args = {shape[2], shape[3]};
            """
                + route_source(mode)
                + "}"
            )
            fn = torch.mps.compile_shader(source).route
            for experts, k, n in [
                (7, 2, 1),
                (32, 4, 61),
                (96, 6, 127),
                (256, 8, 1024),
                (256, 8, 1),
                (512, 16, 17),
                (256, 8, 2048),
            ]:
                for kind in ("ignored", "skew", "mixed"):
                    with self.subTest(mode=mode, e=experts, k=k, n=n, kind=kind):
                        rows = [
                            [
                                -1
                                if kind == "ignored"
                                else 0
                                if kind == "skew"
                                else rng.randrange(-1, experts)
                                for _ in range(k)
                            ]
                            + [17, 31]
                            for _ in range(n)
                        ]
                        tiles = min(
                            n * k,
                            (n * k + width - 1) // width + min(n * k, experts) - 1,
                        )
                        ids = torch.tensor(rows, device="mps", dtype=torch.int32)
                        desc = ids.new_full((1 + 3 * tiles + 8,), -7)
                        entries = ids.new_full((n * k + experts + 8,), -7)
                        fn(
                            ids,
                            desc,
                            entries,
                            ids.new_tensor([experts, k, n, (k + 2) * 4]),
                            threads=experts,
                            group_size=experts,
                        )
                        info, mapped = desc.tolist(), entries.tolist()
                        self.assertTrue(0 <= info[0] <= tiles)
                        self.assertEqual(info[1 + 3 * tiles :], [-7] * 8)
                        self.assertEqual(mapped[n * k + experts :], [-7] * 8)
                        actual = Counter()
                        for t in range(info[0]):
                            expert, start, count = info[1 + 3 * t : 4 + 3 * t]
                            self.assertTrue(
                                0 < count <= width and 0 <= start <= n * k - count
                            )
                            actual.update(
                                (expert, row) for row in mapped[start : start + count]
                            )
                        expected = Counter(
                            (row[j], i * k + j)
                            for i, row in enumerate(rows)
                            for j in range(k)
                            if row[j] >= 0
                        )
                        self.assertEqual(expected, actual)
