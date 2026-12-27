"""CPU checks for the packed weight study. No checkpoint required."""

import unittest
import numpy as np
from validation.gguf.q5_dense_audit import audit, summarize


class DenseAuditTests(unittest.TestCase):
    def test_clean_and_outlier_groups(self):
        rows = np.zeros((2, 176), dtype=np.uint8)
        rows[0, 16:48] = 255
        h, v = audit(rows)
        self.assertEqual((h[0], h[32], v[0], v[16]), (8, 8, 256, 256))
        d = summarize(h, v)
        self.assertEqual(d["byte_side_bytes"], 8 * (1 + 5))
        self.assertEqual(d["tight_side_bits"], 8 * (2 + 34))

    def test_group_order_and_counts(self):
        raw = np.zeros((1, 176), dtype=np.uint8)
        expected = []
        for g in range(8):
            codes = (np.arange(32) + 3 * g) % 32
            codes[:g] = 12
            expected.append(codes)
            raw[0, 16:48] |= ((codes >> 4) << g).astype(np.uint8)
            start = 48 + 32 * (g // 2)
            raw[0, start : start + 32] |= ((codes & 15) << (4 * (g % 2))).astype(
                np.uint8
            )
        h, v = audit(raw)
        a = np.asarray(expected)
        np.testing.assert_array_equal(v, np.bincount(a.ravel(), minlength=32))
        np.testing.assert_array_equal(
            h, np.bincount(((a < 8) | (a >= 24)).sum(axis=1), minlength=33)
        )

    def test_malformed(self):
        with self.assertRaises(ValueError):
            audit(np.zeros((2, 175), dtype=np.uint8))
        with self.assertRaises(ValueError):
            summarize(np.zeros(33), np.zeros(32))
