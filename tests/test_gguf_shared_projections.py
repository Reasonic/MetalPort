"""Check the shared-input verification experiments and recorded device runs."""

import json
from pathlib import Path
from statistics import median
from unittest import TestCase

from validation.gguf import (
    build_projection_plan as plan,
    build_shared_projection as pair,
)
from validation.gguf.build_engine import VERIFICATION
from validation.gguf.audit_shared import check_trace
from validation.gguf.compare_joint import METAL, check_pair


class ProjectionLayout(TestCase):
    def test_trace_accounting(self):
        check_trace(["MP_DEMAND 64 64", "MP_DEMAND 64 128"])
        check_trace(["MP_RETAIN 1", "MP_RETAIN 4"], retain_first=True)
        for lines in (
            ["MP_DEMAND 34 32"],
            ["MP_DEMAND 1 1", "MP_DEMAND 2 2"],
            ["MP_DEMAND 134217729 134217729"],
            ["MP_RETAIN 1"],
        ):
            with self.assertRaises(ValueError):
                check_trace(lines)
        for lines in ([], ["MP_RETAIN 5"]):
            with self.assertRaises(ValueError):
                check_trace(lines, retain_first=True)

    def test_byte_permutation(self):
        for blocks in (4, 30, 64, 128):
            src = bytes(i % 251 for i in range(34 * blocks))
            planes = bytearray(len(src))
            for i in range(blocks):
                p = 32 * blocks + 2 * i
                planes[p : p + 2] = src[34 * i : 34 * i + 2]
                planes[32 * i : 32 * i + 32] = src[34 * i + 2 : 34 * i + 34]
            recovered = bytearray()
            for i in range(blocks):
                p = 32 * blocks + 2 * i
                recovered.extend(planes[p : p + 2])
                for lane in range(4):
                    j = i * 32 + lane * 8
                    recovered.extend(planes[j : j + 8])
            self.assertEqual(recovered, src)

    def test_dispatch_rejects_misses_and_false_positives(self):
        for mode in ("survey", "graph-plan", "shared-q8", "planes-q8", "active-q8"):
            self.assertIn(mode, VERIFICATION)
        log = "".join(
            f"MP_TWIN {shape}\n" * 81
            for shape in (
                "2048 512 4",
                "1024 3584 4",
                "960 320 4",
                "1536 768 8",
                "1280 514 4",
            )
        )
        one_pack = "MP_TWIN 1024 512 4\n" * 81
        pair.check_dispatch("planes2", log)
        pair.check_dispatch("twin1", log + one_pack)
        for mode, bad in (
            ("planes2", log + one_pack),
            ("twin2", log),
            ("control", log),
            ("planes1", log.split("\n", 1)[1]),
            ("planes2", log + "MP_TWIN 1024 512 3\n"),
        ):
            with self.assertRaises(ValueError):
                pair.check_dispatch(mode, bad)
        for module in (plan, pair):
            with self.assertRaises(ValueError):
                module.patch_sources({}, "other")


class ProjectionEvidence(TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1] / "evidence/engine"
        cls.data = json.loads((root / "shared-projections.json").read_text())
        cls.prior = json.loads((root / "components.json").read_text())

    def test_screens(self):
        for key, outputs in (("screen", 18), ("batch", 5)):
            trial = self.data[key]
            self.assertEqual(trial["rounds"], 4)
            self.assertFalse(trial["failures"])
            self.assertEqual(len(trial["outputs"]), outputs)
            self.assertEqual(set(trial["samples_ms"]), set(pair.MODES))
            self.assertEqual(trial["metal_sha256"], self.data["screen"]["metal_sha256"])
            for mode, samples in trial["samples_ms"].items():
                self.assertEqual(len(samples), 4)
                for shape, value in trial["median_ms"][mode].items():
                    self.assertGreater(value, 0)
                    self.assertAlmostEqual(value, median(s[shape] for s in samples))
        for name, (size, digest) in self.data["screen"]["outputs"].items():
            if not name.endswith("_left"):
                left = self.data["screen"]["outputs"][name + "_left"]
                self.assertEqual(size, left[0])
                self.assertNotEqual(digest, left[1])

    def test_request_resets_and_commits(self):
        short = self.data["short"]
        self.assertEqual(
            short["retain"]["dispatch"],
            {
                "MP_RETAIN 1": 70,
                "MP_RETAIN 2": 26,
                "MP_RETAIN 3": 17,
                "MP_RETAIN 4": 50,
            },
        )
        for mode in ("plan", "retain"):
            for a, b in zip(short["control"]["rows"], short[mode]["rows"], strict=True):
                check_pair(a, b)
                self.assertEqual(a["stats"]["predicted_n"], 128)

    def test_model_coverage(self):
        for name, expected in (("q4", 2150), ("q25", 0), ("q35", 330), ("smol", 832)):
            control = self.data["transfer"][name]["runs"]["plan"]
            survey = self.data["survey"][name]
            for k in ("tokens_sha256", "scores_sha256"):
                self.assertEqual(survey[k], control["rows"][0][k])
            for group, rows in (("transfer", "1"), ("transfer2", "2")):
                trial = self.data[group][name]
                self.assertEqual(
                    trial["model_sha256"], self.data["transfer"][name]["model_sha256"]
                )
                for mode, run in trial["runs"].items():
                    self.assertEqual(
                        run["manifest"][METAL],
                        self.data["screen"]["metal_sha256"][mode],
                    )
                    for a, b in zip(control["rows"], run["rows"], strict=True):
                        check_pair(a, b)
                self.assertEqual(
                    sum(trial["runs"]["twin" + rows]["dispatch"].values()), expected
                )
                packed = trial["runs"]["planes" + rows]
                self.assertLessEqual(packed["prepare"]["bytes"], 128 << 20)
                self.assertEqual(bool(packed["prepare"]["bytes"]), bool(expected))
            active = self.data["active"][name]
            for a, b in zip(control["rows"], active["rows"], strict=True):
                check_pair(a, b)
            calls = active["dispatch"]
            size = sum(
                int(k.split()[1]) * v
                for k, v in calls.items()
                if k.startswith("MP_DEMAND ")
            )
            self.assertLessEqual(size, 128 << 20)
            self.assertEqual(bool(size), bool(expected))
            self.assertEqual(
                sum(v for k, v in calls.items() if k.startswith("MP_TWIN ")),
                {"q4": 2150, "q25": 0, "q35": 242, "smol": 663}[name],
            )

            self.assertEqual(
                size,
                max(
                    (int(k.split()[2]) for k in calls if k.startswith("MP_DEMAND ")),
                    default=0,
                ),
            )
            if expected:
                self.assertGreater(
                    sum(v for k, v in calls.items() if k.startswith("MP_TWIN ")),
                    sum(packed["dispatch"].values()),
                )

    def test_alternating_pairs(self):
        from metalport.gguf.engine_benchmark import summarize

        timings = self.data["timing"]
        self.assertEqual(set(timings), {"smol", "q25", "q35"})
        for name, run in timings.items():
            trial = self.data["transfer2"][name]
            self.assertEqual(run["model_sha256"], trial["model_sha256"])
            for key, mode in (("control", "plan"), ("candidate", "twin2")):
                self.assertEqual(run["builds"][key], trial["runs"][mode]["manifest"])
            self.assertEqual(set(run["cases"]), {"code", "copy"})
            for case, row in run["cases"].items():
                if case == "code":
                    self.assertEqual(
                        row["scores_sha256"],
                        self.data["diverse"][name][case]["scores_sha256"],
                    )
                self.assertEqual(len(row["pairs"]), 5)
                for x in row["pairs"]:
                    for k in (
                        "cache_n",
                        "draft_n",
                        "accepted_n",
                        "rejections",
                        "widths",
                        "prompt_ends",
                    ):
                        self.assertEqual(x["control"][k], x["candidate"][k])
                    self.assertEqual(x["control"]["cache_n"], 0)
                expected = summarize(
                    [
                        dict(direct=x["control"], candidate=x["candidate"])
                        for x in row["pairs"]
                    ]
                )
                expected["control_ms"] = expected.pop("direct_ms")
                self.assertEqual(row["summary"], expected)

    def test_long_runs(self):
        self.assertEqual(self.data["model_sha256"], self.prior["model_sha256"])
        rows = self.data["long"]
        modes = {"control", "plan", "retain", "twin2", "planes2", "active2"}
        self.assertEqual(len(rows), len(modes) * 2)
        for n in (16384, 32768):
            group = {x["mode"]: x for x in rows if x["stats"]["prompt_n"] == n}
            self.assertEqual(set(group), modes)
            ref = next(
                x
                for x in self.prior["long"]
                if x["mode"] == "control" and x["stats"]["prompt_n"] == n
            )
            for mode, row in group.items():
                check_pair(ref, row)
                if mode == "active2":
                    self.assertEqual(
                        row["manifest"], self.data["active"]["q4"]["manifest"]
                    )
                else:
                    variant = "plan" if mode == "retain" else mode
                    self.assertEqual(
                        row["manifest"][METAL],
                        self.data["screen"]["metal_sha256"][variant],
                    )
            self.assertEqual(group["plan"]["manifest"], group["retain"]["manifest"])

    def test_diverse(self):
        self.assertEqual(set(self.data["diverse"]), set(self.prior["transfer"]))
        for model, requests in self.data["diverse"].items():
            self.assertEqual(set(requests), {"structured", "multilingual", "code"})
            for case, row in requests.items():
                self.assertEqual(set(row["checks"]), {"direct", "lookup", "mtp"})
                for key in ("input_sha256", "output_sha256", "scores_sha256"):
                    self.assertEqual(
                        row[key], self.prior["transfer"][model]["tiled"][case][key]
                    )
