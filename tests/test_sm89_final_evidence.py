"""Ensure U17-B coverage and numeric controls cannot silently regress."""

import json
import unittest

from benchmarks.field import verify_sm89_final as final
from benchmarks.field.verify_sm89_gaps import entries


def report(name, version="2.9.1", folder=final.REPORTS):
    return json.loads((folder / f"{name}-{version}.json").read_bytes())


class MachinePanel(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.now = entries(report("binary"))
        cls.stress = report("sm89_final")

    def test_paired_reports(self):
        left, right = [final.audit(v) for v in final.VERSIONS]
        self.assertEqual(left, right)

    def test_arithmetic_cannot_reuse_prior_seed_or_omit_faults(self):
        data = report("sm89_calls", folder=final.CALL_REPORTS)
        with self.assertRaises(AssertionError):
            final.verify_arithmetic(data, self.now, None, seed=731167)
        data = report("sm89_calls")
        data["returns"][0]["return_faults"] -= 1
        with self.assertRaises(AssertionError):
            final.verify_arithmetic(data, self.now, None, seed=731167)

    def test_regression_cannot_hide_in_paired_totals(self):
        old = entries(report("binary", folder=final.BASE))
        for layout in final.MACHINE:
            rows = entries(report("binary"))
            rows["primary", 55]["results"][layout] = {"rejected": "bad high address"}
            with self.assertRaises(AssertionError):
                final.check_all(rows, old)
            rows = entries(report("binary"))
            rows["reserve", 63]["sha256"][layout] = "e" * 64
            with self.assertRaises(AssertionError):
                final.check_all(rows, old)

    def test_short_replay_is_rejected(self):
        replay = report("sm89_final")["gains"]
        replay["results"][0]["launches"] -= 1
        with self.assertRaises(AssertionError):
            final.replay(replay, self.now, final.GAINS, final.SEED, final.PAIRS)

    def test_preserves_timestep_discrepancy(self):
        data = report("sm89_boundaries")
        for row in data["rows"]:
            for result in row.get("precision", []):
                result["outside"] = 0
        with self.assertRaises(AssertionError):
            final.check_boundaries(data, self.now, self.stress["probes"])

    def test_control_and_reduced_reference_are_independent(self):
        data = report("sm89_precision")
        for layout in data["layouts"].values():
            for row in layout["rows"]:
                row["compensated"]["pytorch"] = row["compensated"]["reduced"]
        with self.assertRaises(AssertionError):
            final.check_precision(data, self.now)

    def test_invalid_buffer_must_roll_back(self):
        data = report("sm89_boundaries")
        data["rollback"].pop()
        with self.assertRaises(AssertionError):
            final.check_boundaries(data, self.now, self.stress["probes"])

    def test_diagnostic_cannot_count_an_unreached_return(self):
        data = report("sm89_continuations")
        row = next(
            r for r in data["rows"] if r["id"] == 169 and r["panel"] == "primary"
        )
        site = row["forced"]["sites"][-1]
        site["taken"] = [False] * len(site["taken"])
        with self.assertRaises(AssertionError):
            final.check_calls(data, self.now, self.stress["inventory"], None)

    def test_forced_return_cannot_be_relabelled_as_observed(self):
        data = report("sm89_continuations")
        row = next(r for r in data["rows"] if r["forced"])
        unobserved = next(s for s in row["sites"] if not any(s["taken"]))
        unobserved["taken"][0] = True
        with self.assertRaises(AssertionError):
            final.check_calls(data, self.now, self.stress["inventory"], None)

    def test_repeated_wheel_results_cannot_borrow_atomic_exception(self):
        order = report("wheel_order")
        wheel = report("wheel_binary")
        final.check_stable_order(wheel, order)
        first = order["rows"][0]["histogram"]
        first[0][1] -= 1
        first.append([0.0, 1])
        with self.assertRaises(AssertionError):
            final.check_stable_order(wheel, order)
