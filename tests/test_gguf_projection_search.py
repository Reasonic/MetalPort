"""Indexing, fallback, and timing checks for cross-operation projection layouts."""

from collections import Counter
from pathlib import Path
import json
from statistics import median
from unittest import TestCase

from validation.gguf import (
    build_q5_planes as planes,
    build_q5_joint_layout as joint,
    build_mixed_projection as mixed,
)
from validation.gguf.compare_joint import check_pair, METAL
from validation.gguf.projection_search import rank
from validation.gguf.build_engine import VERIFICATION


class Layout(TestCase):
    def test_unique_q5_bytes(self):
        # Distinct symbolic indices catch aliasing even if bytes happen to match.
        for width in planes.LAYOUTS:
            for transposed in (False, True):
                for rows, nb in ((3, 4), (8, 5), (2, 8)):
                    count = nb * rows
                    dest = [None] * (176 * count)
                    for i in range(count):
                        j = (i % nb) * rows + i // nb if transposed else i
                        for a, b, size in (
                            (0, j * 16, 16),
                            (16, 16 * count + j * 32, 32),
                            *(
                                (48 + off, (48 + off) * count + j * width, width)
                                for off in range(0, 128, width)
                            ),
                        ):
                            dest[b : b + size] = range(176 * i + a, 176 * i + a + size)
                    self.assertEqual(sorted(dest), list(range(176 * count)))
                    for row in range(rows):
                        for block in range(nb):
                            j = block * rows + row if transposed else row * nb + block
                            base = (row * nb + block) * 176
                            self.assertEqual(dest[16 * j], base)
                            self.assertEqual(dest[16 * count + 32 * j + 31], base + 47)
                            for off in range(0, 128, 8):
                                start = (
                                    (48 + off // width * width) * count
                                    + j * width
                                    + off % width
                                )
                                self.assertEqual(
                                    dest[start : start + 8],
                                    list(range(base + 48 + off, base + 56 + off)),
                                )

    def test_job_partition(self):
        for m, n in ((128, 128), (768, 128), (128, 768), (516, 260)):
            # m and n count jobs. Each job produces two rows times four tokens.
            common = min(m, n)
            jobs = []
            for j in range(m + n):
                if j < 2 * common:
                    j = j // 2 + (j % 2) * m
                elif m > n:
                    j -= n
                jobs.append(j)
            self.assertEqual(sorted(jobs), list(range(m + n)))
            for width in (m, n):
                original = Counter(
                    (i % (width // 2), i // (width // 2)) for i in range(width)
                )
                adjacent = Counter(divmod(i, 2) for i in range(width))
                self.assertEqual(original, adjacent)

    def test_reject_unknown_layout(self):
        for module in (mixed, planes, joint):
            with self.assertRaises(ValueError):
                module.patch_sources({}, "bad")
        for key in ("combined-projections", "mixed-56", "packed-q5"):
            self.assertIn(key, VERIFICATION)

    def test_rank_requires_control_and_identical_builds(self):
        with self.assertRaises(ValueError):
            rank([])
        with self.assertRaises(ValueError):
            rank([{"median_ms": {}}])
        times = dict(full=1.0, partial=2.0, medium=3.0)
        trial = dict(
            suite="q5-edges",
            median_ms={"control": times, "candidate": times},
            failures={},
            metal_sha256={"candidate": "a"},
        )
        self.assertEqual(rank([trial]), [(1.0, "candidate")])
        with self.assertRaises(ValueError):
            rank([trial, dict(trial, metal_sha256={"candidate": "b"})])


class SearchEvidence(TestCase):
    @classmethod
    def setUpClass(cls):
        root = Path(__file__).resolve().parents[1] / "evidence/engine"
        cls.data = json.loads((root / "projection-search.json").read_text())
        cls.prior = json.loads((root / "shared-projections.json").read_text())

    def test_screens(self):
        screens = self.data["screens"]
        for key, trial in screens.items():
            self.assertFalse(trial["failures"], key)
            self.assertEqual(
                trial["rounds"], 6 if key.startswith(("mixedcheck", "final5-")) else 4
            )
            self.assertEqual(set(trial["samples_ms"]), set(trial["median_ms"]))
            self.assertEqual(set(trial["samples_ms"]), set(trial["metal_sha256"]))
            self.assertEqual(
                trial["metal_sha256"]["control"],
                self.prior["screen"]["metal_sha256"]["control"],
            )
            for mode, samples in trial["samples_ms"].items():
                self.assertEqual(len(samples), trial["rounds"])
                for shape, value in trial["median_ms"][mode].items():
                    self.assertEqual(value, median(s[shape] for s in samples))
                    self.assertGreater(value, 0)
        initial = []
        splits = []
        for i in range(0, 72, 9):
            initial += rank([screens[f"wave-{i}"]], prefix="joint5_")
        for i in range(0, 30, 6):
            splits += rank(
                [screens[f"split-{i}-{name}"] for name in ("verify-q5", "q5-repeat")],
                prefix="split",
            )
        self.assertEqual({m for _, m in initial}, set(joint.MODES) - {"control"})
        self.assertEqual({m for _, m in splits}, set(planes.MODES) - {"control"})
        last = rank(
            [
                screens["final5-" + s]
                for s in ("q5-transfer", "q5-edges", "verify-q5", "q5-repeat")
            ],
            joint_final=True,
        )
        self.assertEqual({m for _, m in last}, {m for _, m in sorted(initial)[:10]})
        for name, ranking in (
            ("joint", last),
            ("split", sorted(splits)),
            ("mixed", rank([screens["mixedcheck"]])),
        ):
            self.assertEqual(
                [m for _, m in ranking], [m for _, m in self.data["ranking"][name]]
            )
            for a, b in zip(ranking, self.data["ranking"][name], strict=True):
                self.assertAlmostEqual(a[0], b[0])

    def test_fresh_requests(self):
        refs = {
            x["stats"]["prompt_n"]: x
            for x in self.prior["long"]
            if x["mode"] == "control"
        }
        self.assertEqual(len(self.data["races"]["race5"]), 32)
        self.assertEqual(len(self.data["races"]["racecombo"]), 12)
        self.assertEqual(len(self.data["interruptions"]), 3)
        self.assertEqual(len(self.data["screens"]), 29)
        for rows in self.data["races"].values():
            seen = set()
            for row in rows:
                n = row["stats"]["prompt_n"]
                check_pair(refs[n], row)
                key = (row["mode"], n, row["round"])
                self.assertNotIn(key, seen)
                seen.add(key)
                self.assertEqual(
                    row["manifest"],
                    {**refs[n]["manifest"], METAL: self.data["libraries"][row["mode"]]},
                )

    def test_real_weight_counts_and_copy_samples(self):
        weights = self.data["weight_counts"]
        self.assertEqual(set(weights), {"q4", "q25", "q35", "smol"})
        self.assertEqual(
            sum(x["matrices"] for group in weights.values() for x in group.values()),
            1033,
        )
        for group in weights.values():
            for key, x in group.items():
                dtype, k, m = key.split()
                count = x["matrices"] * int(m)
                self.assertEqual(x["rows"], count)
                self.assertEqual(x["weights"], count * int(k))
                block, size = {
                    "Q5_K": (256, 176),
                    "Q6_K": (256, 210),
                    "Q8_0": (32, 34),
                }[dtype]
                self.assertEqual(x["blocks"] * block, x["weights"])
                self.assertEqual(x["blocks"] * size, x["bytes"])
                self.assertLessEqual(x["zero_blocks"] * block, x["zero_weights"])
                self.assertLessEqual(x["zero_rows"] * int(k), x["zero_weights"])
        large = weights["q4"]["Q5_K 2048 12288"]
        self.assertEqual(large["matrices"], 30)
        for k in ("zero_rows", "zero_blocks", "duplicate_rows", "duplicate_blocks"):
            self.assertEqual(large[k], 0)
        self.assertEqual(len(self.data["cpu_packing_ms"]), 10)
        for group in self.data["cpu_packing_ms"].values():
            self.assertEqual(len(group), 8)
            for times in group:
                self.assertEqual(len(times), 16)
                self.assertGreater(min(times), 0)

    def test_short_model_graphs(self):
        reference = self.prior["transfer"]["q4"]["runs"]["plan"]["rows"]
        self.assertEqual(len(self.data["proof"]), 4)
        for name, run in self.data["proof"].items():
            mode = name.removeprefix("proof5-")
            self.assertEqual(run["manifest"][METAL], self.data["libraries"][mode])
            for a, b in zip(reference, run["rows"], strict=True):
                check_pair(a, b)
            counters = run["dispatch"]
            size = sum(
                int(k.split()[1]) * v
                for k, v in counters.items()
                if k.startswith("MP_DEMAND ")
            )
            self.assertLessEqual(size, 768 << 20)
            self.assertEqual(size > 0, mode.startswith(("joint5_", "split")))
            if mode == "combined-projections":
                self.assertEqual(counters, {"MP_TWIN 2048 512 4": 2150})
            if mode.startswith("joint5_"):
                self.assertTrue(any(k.startswith("MP_PANEL5 ") for k in counters))
        counts = self.data["cross"]["cross5-alternating-q25"]["audit"]["dispatch"]
        self.assertEqual(counts["MP_MIXED 1536 1536 4 256 5 6"], 168)

    def test_transfer(self):
        self.assertEqual(len(self.data["cross"]), 12)
        for name, run in self.data["cross"].items():
            model = name.split("-")[-1]
            original = self.prior["transfer"][model]
            self.assertEqual(run["model_sha256"], original["model_sha256"])
            self.assertEqual(run["builds"]["candidate"], run["audit"]["manifest"])
            for a, b in zip(
                original["runs"]["plan"]["rows"], run["audit"]["rows"], strict=True
            ):
                check_pair(a, b)
            for case, r in run["diverse"].items():
                for k in ("input_sha256", "output_sha256", "scores_sha256"):
                    self.assertEqual(r[k], self.prior["diverse"][model][case][k])
            for r in run["cases"].values():
                self.assertEqual(len(r["pairs"]), 5)
