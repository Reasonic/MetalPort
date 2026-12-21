"""Independent boundary checks for the conditional SM89 arithmetic proof."""

import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from benchmarks.field.return_reciprocals import (
    LIMIT,
    reference,
    refinement,
    sweep,
)
from benchmarks.field.verify_return_bounds import ROOT, verify_division


class ReciprocalTests(unittest.TestCase):
    def test_round_up_not_nearest(self):
        d = np.array(
            [2**24 - 1, 2**24 + 1, 2**25 + 1, LIMIT - 1, LIMIT], dtype=np.uint64
        )
        rounded = np.array(
            [2**24 - 1, 2**24 + 2, 2**25 + 4, LIMIT, LIMIT], dtype=np.float64
        )
        expected = (1 / rounded).astype(np.float32).view(np.uint32)
        np.testing.assert_array_equal(reference(d), expected)

    def test_quotient_at_divisor_and_sign_boundaries(self):
        d = np.unique(
            np.array(
                [
                    n
                    for k in range(27)
                    for n in ((1 << k) - 1, 1 << k, (1 << k) + 1)
                    if 0 < n <= LIMIT
                ],
                dtype=np.uint64,
            )
        )
        near = reference(d)
        for bits in (near - 1, near, near + 1):
            m, _ = refinement(d, bits)
            end = np.full_like(d, 2**31 - 1)
            for x in (d - 1, d, d + 1, end - end % d - 1, end - end % d, end):
                q = (x * m) >> 32
                r = x - q * d
                self.assertTrue((r < 2 * d).all())
                np.testing.assert_array_equal(q + (r >= d), x // d)

    def test_bad_seed_rejected(self):
        with self.assertRaises(AssertionError):
            refinement(
                np.array([1], dtype=np.uint64), np.array([0x3F800002], dtype=np.uint32)
            )

    def test_chunk_boundaries(self):
        self.assertEqual(sweep(257, 17), sweep(257, 257))

    def test_cannot_claim_a_different_return_or_image(self):
        data = json.loads((ROOT / "division.json").read_text())
        local = {("primary", 78, c) for c in data["excluded"]}
        row = next(
            r
            for r in json.loads((ROOT / "bounds.json").read_bytes())["rows"]
            if (r["panel"], r["id"]) == ("primary", 78)
        )
        verify_division(row, local)
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp)
            for field, val in (
                ("sha256", "0" * 64),
                ("excluded", data["excluded"][:-1] + [496]),
            ):
                (path / "division.json").write_text(json.dumps(data | {field: val}))
                with self.assertRaises(AssertionError):
                    verify_division(row, local, path)


if __name__ == "__main__":
    unittest.main()
