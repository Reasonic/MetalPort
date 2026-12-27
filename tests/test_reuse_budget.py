import unittest

from validation.gguf.reuse_budget import compare_mlx, saved_fraction


class ReuseBudgetTests(unittest.TestCase):
    def test_only_affected_work_changes(self):
        self.assertAlmostEqual(saved_fraction(0.10, 2.5), 0.06)
        self.assertEqual(saved_fraction(0, 2.5), 0)
        self.assertLess(saved_fraction(0.4, 0.9), 0)
        for args in ((-1, 2), (1.2, 2), (1, 0), (0.5, float("nan"))):
            with self.assertRaises(ValueError):
                saved_fraction(*args)

    def test_grouping_and_pairing_are_not_additive(self):
        base = dict(n=2048, skew=True, exact=True, routes="a", output="b", control_ms=20)
        ordered = dict(base, mode="ordered", reuse_ms=12)
        paired = dict(base, mode="pair", reuse_ms=10)
        ratios = compare_mlx([ordered, paired], True)
        self.assertEqual(ratios["paired_over_unordered"], 2)
        self.assertEqual(ratios["paired_over_grouped"], 1.2)
        for bad in [{"routes":"c"}, {"exact":False}, {"output":"x"}, {"reuse_ms":0}]:
            with self.assertRaises(ValueError):
                compare_mlx([ordered, dict(paired, **bad)], True)
        with self.assertRaises(ValueError):
            compare_mlx([ordered, ordered, paired], True)
