"""CPU tests for the field replay evidence audit."""

import unittest
from unittest.mock import patch

from benchmarks.field.verify_architectures import audit, order_control
from benchmarks.field.binary import FORMATS, PANELS


def report():
    fields = dict(launches=2, guards=2, max_abs=0)
    return dict(
        arch=90,
        seed=1234,
        pairs=1,
        guard_seed=984173,
        implicit_fallback=False,
        software=dict(torch="test", runtime_sha256="a" * 64),
        inputs={
            panel: dict(manifest="test", files_sha256="b" * 64) for panel in PANELS
        },
        probes=[
            dict(fields, changed=fields, corrupt_rejected=2, sha256=f"{i:064x}")
            for i in range(50)
        ],
        results=[
            dict(
                panel=panel,
                layout=layout,
                id=i,
                launches={("primary", 150): 4, ("reserve", 58): 6}.get((panel, i), 2),
                guards=1,
                max_abs=0,
            )
            for panel in PANELS
            for layout in FORMATS[3:]
            for i in range(200)
        ],
    )


class Evidence(unittest.TestCase):
    @patch(
        "benchmarks.field.verify_architectures.read", return_value=dict(manifest="test")
    )
    def test_requires_full_inventory(self, _read):
        original = report()
        self.assertEqual(audit(original)["launches"], 1612)
        for field, value in [
            ("implicit_fallback", True),
            ("arch", 100),
            ("results", original["results"][1:]),
            ("probes", original["probes"] * 2),
        ]:
            with self.subTest(field=field), self.assertRaises(AssertionError):
                audit(dict(original, **{field: value}))
        for key, bad in [
            ("guards", 0),
            ("launches", 1),
            ("max_abs", float("nan")),
            ("supplemented", [1]),
            ("panel", "other"),
        ]:
            data = report()
            data["results"][3][key] = bad
            with self.subTest(key=key), self.assertRaises(AssertionError):
                audit(data)

    def test_atomic_control_requires_variation_within_each_layout(self):
        data = report()
        data["results"][350]["max_abs"] = 1e-6
        rows = [
            dict(
                panel="primary",
                id=150,
                seed=1234,
                trial=j,
                hist={k: [[0, 16], [1e-6, 16]] for k in FORMATS[3:]},
            )
            for j in range(4)
        ]
        control = dict(software=data["software"], repeat=32, rows=rows)
        self.assertEqual(order_control(data, control), 256)
        for bad in (
            None,
            dict(control, rows=rows[:-1]),
            dict(control, rows=rows + rows),
            dict(control, software={}),
        ):
            with self.assertRaises(AssertionError):
                order_control(data, bad)
        for row in rows:
            row["hist"]["cubin"] = [[1e-6, 32]]
        with self.assertRaises(AssertionError):
            order_control(data, control)
