"""Avoid reporting mismatched chip comparisons or stale timing summaries."""

from copy import deepcopy
import unittest

from validation.affine_reuse.compare import compare


class CompareQ4(unittest.TestCase):
    def setUp(self):
        self.a = dict(
            layer=0,
            mlx="0.32.5",
            checkpoint="fixture",
            hashes={"weight": "w"},
            rows=[
                dict(
                    name="uniform",
                    n=64,
                    x="x",
                    routes="ids",
                    exact=True,
                    reordered=True,
                    output="bytes",
                    repeat=1,
                    wins=12,
                    times_ms=[[2.0] * 12, [1.0] * 12],
                    control_ms=2.0,
                    reuse_ms=1.0,
                    speedup=2.0,
                )
            ],
        )
        self.b = deepcopy(self.a)

    def test_cross_chip(self):
        self.assertTrue(compare(self.a, self.b)[0]["identical_across_chips"])
        self.b["rows"][0]["output"] = "other"
        self.assertFalse(compare(self.a, self.b)[0]["identical_across_chips"])

    def test_reject_different_work(self):
        for field, value in (
            ("x", "different"),
            ("routes", "other"),
            ("exact", False),
            ("repeat", 3),
            ("wins", 11),
            ("speedup", 3),
            ("times_ms", [[2.0] * 12, [float("nan")] * 12]),
        ):
            with self.subTest(field=field), self.assertRaises(ValueError):
                b = deepcopy(self.a)
                b["rows"][0][field] = value
                compare(self.a, b)
        self.b["hashes"]["weight"] = "other"
        with self.assertRaises(ValueError):
            compare(self.a, self.b)

    def test_reject_mixed_routing_policies(self):
        self.b.update(baseline="ordered", candidate="paired")
        with self.assertRaises(ValueError):
            compare(self.a, self.b)
        self.a.update(baseline="ordered", candidate="paired")
        self.a["rows"][0]["paired"] = False
        self.b["rows"][0]["paired"] = True
        with self.assertRaises(ValueError):
            compare(self.a, self.b)
