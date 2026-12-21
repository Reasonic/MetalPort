import unittest
from benchmarks.community import compare, matrix


class MatrixTests(unittest.TestCase):
    def setUp(self):
        self.report = compare.read(
            compare.EVIDENCE / "community/hardware/m5-2.14.0.json"
        )

    def test_brand_labels_do_not_inherit_another_devices_result(self):
        for chip in ("Apple M1", "Apple M2 Pro", "Apple M3 Max", "Apple M4 Pro"):
            with self.subTest(chip=chip):
                report = dict(
                    self.report, hardware=dict(self.report["hardware"], chip=chip)
                )
                out = matrix.matrix([report])
                self.assertIn(f"| {chip} | 10 |", out)
                self.assertIn("| Apple M4 | — |", out)
                self.assertEqual(out.count("Pending"), 3 if chip == "Apple M1" else 4)

    def test_partial_validation_stays_visible(self):
        checks = dict(self.report["validation"])
        checks["FastWan rotary"] = "skipped (MLX not installed)"
        checks["packed projection"] = "rejected"
        self.assertIn(
            "27/29 | 1 | 1 |", matrix.matrix([dict(self.report, validation=checks)])
        )
        del checks["packed projection"]
        with self.assertRaisesRegex(ValueError, "Incomplete device checks"):
            matrix.matrix([dict(self.report, validation=checks)])

    def test_reference_and_controls(self):
        self.assertEqual(len(compare.quick(self.report)), 12)
        with self.assertRaisesRegex(ValueError, "tuning settings"):
            compare.quick(dict(self.report, autotune=False))
        with self.assertRaisesRegex(ValueError, "runtime hash"):
            compare.quick(
                dict(
                    self.report,
                    software=dict(self.report["software"], runtime_sha256="bad"),
                )
            )
