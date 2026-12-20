"""Regression checks for the checked-in device-function reports. No GPU needed."""

import json
import unittest

from benchmarks.field.verify_binary import verify
from benchmarks.field.verify_sm89_calls import (
    REPORTS,
    audit,
    entries,
    verify_arithmetic,
    verify_paths,
)


def read(name):
    return json.loads((REPORTS / f"{name}-2.9.1.json").read_bytes())


class DeviceEvidence(unittest.TestCase):
    def test_same_coverage_and_sites_across_builds(self):
        self.assertEqual(audit("2.9.1"), audit("2.14.0"))

    def test_atomic_order_requires_independent_evidence(self):
        data, control = read("binary"), read("binary_order")
        row = entries(data)["primary", 150]
        # Both maxima occurred on this exact binary and runtime.
        row["results"]["cubin"]["max_abs"] = 2**-22
        with self.assertRaises(AssertionError):
            verify(data)
        verify(data, atomic_order=control)
        row["results"]["cubin"]["max_abs"] = 2**-20
        with self.assertRaises(AssertionError):
            verify(data, atomic_order=control)
        row["results"]["cubin"]["max_abs"] = 2**-22
        row["results"]["cubin"]["guards"] += 1
        with self.assertRaises(AssertionError):
            verify(data, atomic_order=control)

    def test_controls_cannot_be_shared_between_different_images(self):
        data, control = read("binary"), read("binary_order")
        control["sha256"]["cubin"] = "0" * 64
        with self.assertRaises(AssertionError):
            verify(data, atomic_order=control)

    def test_missing_probe_or_fault_is_detected(self):
        now = entries(read("binary"))
        census = read("sm89_replay")["inventory"]
        paths = read("sm89_paths")
        paths["rows"][0]["probes"].pop()
        with self.assertRaises(AssertionError):
            verify_paths(paths, now, census, None)
        calls = read("sm89_calls")
        calls["returns"][0]["return_faults"] -= 1
        with self.assertRaises(AssertionError):
            verify_arithmetic(calls, now, None)

    def test_followup_reports_match(self):
        from benchmarks.field.verify_sm89_helpers import audit as followup

        self.assertEqual(followup("2.9.1"), followup("2.14.0"))

    def test_forced_copy_path_is_required(self):
        from benchmarks.field.verify_sm89_helpers import (
            REPORTS as results,
            check_sites,
            selected,
        )

        current = entries(json.loads((results / "binary-2.9.1.json").read_bytes()))
        rows = json.loads((results / "sm89_helpers-2.9.1.json").read_bytes())["probes"]
        row = next(r for r in rows if (r["panel"], r["id"]) == ("primary", 194))
        row["sites"][0]["taken"][-1] = False
        with self.assertRaises(AssertionError):
            check_sites(rows, selected("2.9.1"), current, None)


class StorageEvidence(unittest.TestCase):
    def setUp(self):
        from benchmarks.field.verify_sm89_storage import REPORTS as storage

        def get(name):
            return json.loads((storage / f"{name}-2.9.1.json").read_bytes())

        self.full = entries(get("binary"))
        self.stress = get("sm89_storage")
        self.edges = get("sm89_storage_edges")

    def test_build_agreement(self):
        from benchmarks.field.verify_sm89_storage import audit as verify_storage

        self.assertEqual(verify_storage("2.9.1"), verify_storage("2.14.0"))

    def test_replay_cannot_drop_a_guard_or_hide_an_extra_input(self):
        from benchmarks.field.verify_sm89_storage import check_replay, SM89_STORAGE

        gains = {(p, i) for p, ids in SM89_STORAGE.items() for i in ids}
        row = next(r for r in self.stress["results"] if "supplemented" in r)
        row["guards"] -= 1
        with self.assertRaises(AssertionError):
            check_replay(self.stress, gains, self.full)
        row["guards"] += 1
        row.pop("supplemented")
        with self.assertRaises(AssertionError):
            check_replay(self.stress, gains, self.full)

    def test_required_slow_path_cannot_be_bypassed(self):
        from benchmarks.field.verify_sm89_storage import check_edges

        site = self.edges["rows"][0]["sites"][0]
        site["taken"] = [False] * len(site["taken"])
        with self.assertRaises(AssertionError):
            check_edges(self.edges, self.stress["probes"], self.full)

    def test_equal_totals_cannot_hide_a_regression(self):
        from benchmarks.field.verify_sm89_storage import (
            BASE,
            check_coverage,
            SM89_STORAGE,
        )

        prior = entries(json.loads((BASE / "binary-2.9.1.json").read_bytes()))
        gains = {(p, i) for p, ids in SM89_STORAGE.items() for i in ids}
        check_coverage(prior, self.full, gains)
        for layout in ("cubin", "native.fatbin"):
            good = self.full["primary", 172]["results"]
            bad = self.full["primary", 162]["results"]
            good[layout], bad[layout] = bad[layout], good[layout]
        with self.assertRaises(AssertionError):
            check_coverage(prior, self.full, gains)
