"""CPU tests for the field replay evidence audit."""

import gzip
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from benchmarks.field.verify_architectures import audit, order_control, read_report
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
    def test_failure_preserves_input_pair_and_image(self):
        from benchmarks.field import sm89_replay as replay

        with (
            patch.object(replay, "cases", return_value={84: [object()]}),
            patch.object(replay, "prepare"),
            patch.object(replay, "launch", side_effect=AssertionError("guard")),
            self.assertRaisesRegex(AssertionError, "guard") as result,
        ):
            replay.run_panel(Path("bin"), "primary", [84], None, seed=130, pairs=1)
        self.assertEqual(
            result.exception.__notes__,
            ["bin/primary/84.cubin pair=0 seed=130 guard_seed=None"],
        )

    @patch(
        "benchmarks.field.verify_architectures.read", return_value=dict(manifest="test")
    )
    def test_direct_ptx_does_not_substitute_for_machine_code(self, _read):
        base = report()
        inputs = {k: dict(v, nvrtc="12.8.93") for k, v in base["inputs"].items()}
        text = dict(
            base,
            inputs=inputs,
            format="ptx",
            arch=101,
            probes=[],
            results=[
                dict(r, layout="ptx") for r in base["results"] if r["layout"] == "cubin"
            ],
        )
        row = audit(text)
        self.assertEqual(
            (row["kernels"], row["launches"], row["probe_launches"]), (400, 806, 0)
        )
        for key, value in [
            ("arch", 90),
            ("inputs", base["inputs"]),
            ("format", "machine"),
            ("probes", base["probes"]),
            ("results", text["results"][:-1]),
        ]:
            with self.subTest(key=key), self.assertRaises(AssertionError):
                audit(dict(text, **{key: value}))

    def test_archive_integrity(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "replay.json.gz"
            data = b'{"test":1}\n'
            path.write_bytes(gzip.compress(data, mtime=0))
            self.assertEqual(read_report(path), data)
            path.write_bytes(path.read_bytes()[:-4])
            with self.assertRaises(EOFError):
                read_report(path)

    @patch(
        "benchmarks.field.verify_architectures.read", return_value=dict(manifest="test")
    )
    def test_requires_full_inventory(self, _read):
        original = report()
        self.assertEqual(audit(original)["launches"], 1612)
        for field, value in [
            ("implicit_fallback", True),
            ("arch", 111),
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
