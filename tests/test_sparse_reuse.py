import unittest

from validation.gguf.sparse_reuse import coverage


class SparseReuseTest(unittest.TestCase):
    def test_negative_bias_and_partial_group(self):
        row = list(range(35)) + [-1] * 29
        other = [x - (0x4400 << 16) for x in range(35)] + [0xffffffff] * 29
        result = coverage([[row, other]], 35)
        self.assertEqual(result["matched_groups"], 2)
        self.assertEqual(result["reusable_reads"], 35)
        self.assertEqual(result["fraction"], .5)

    def test_same_keys_shifted_one_position(self):
        self.assertEqual(coverage([[range(64), range(1, 65)]], 65)["fraction"], 0)
        self.assertEqual(coverage([[range(35), range(34)]], 35)["reusable_reads"], 32)

    def test_no_cross_sequence_or_double_count(self):
        row = list(range(32))
        result = coverage([[row] * 3, [row]], 32)
        self.assertEqual((result["pairs"], result["fraction"]), (1, .25))

    def test_skipped_groups_keep_their_positions(self):
        masked = [(0xfbff << 16) | i for i in range(32)]
        result = coverage([[masked + [32], range(33)]], 33)
        self.assertEqual((result["reads"], result["reusable_reads"]), (34, 1))
        self.assertEqual(coverage([[masked, masked]], 32)["fraction"], 0)
        self.assertEqual(coverage([[[0] + masked[1:], range(32)]], 32)["fraction"], .5)

    def test_invalid_packing(self):
        for values in ([-1, 0], [0, 0], [1, 0], [5], [0x7c000000], [1 << 32]):
            with self.assertRaises(ValueError):
                coverage([[values]], 5)
        with self.assertRaises(ValueError):
            coverage([], 65536)
