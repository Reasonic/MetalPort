"""Check GPU attribution, lane permutations, edge tiles and fresh-request audits."""

from collections import Counter
from pathlib import Path
import json
from unittest import TestCase

from validation.gguf import build_q5_lanes, build_q5_tiles, profile_components
from validation.gguf.compare_joint import METAL, check_pair
from validation.gguf.screen_schedules import check_q5_tiles


class Attribution(TestCase):
    def test_complete_profile(self):
        lines = [
            "MPPHASE 7 4 4 4 8",
            "MPTRACE 7 4 7 8 MUL_MAT_ID MUL_MAT_ID~MUL_MAT_ID~SWIGLU 512x8x4x1 3.25",
            "MPTRACE 7 7 8 8 FLASH_ATTN_EXT FLASH_ATTN_EXT 32x8x4x1 1.25",
            "MPTRACE 7 0 2 8 MUL_MAT MUL_MAT~DSV4_HC_PRE 512x4x1x1/q6_K:256x512x1x1 1.5",
            "MPTRACE 7 2 4 8 MUL_MAT MUL_MAT 2048x4x1x1/q5_K:512x2048x1x1 4.0",
        ]
        phase = profile_components.report(iter(lines))["verification/4"]
        self.assertEqual(
            phase["components_ms"], {"dense": 5.5, "experts": 3.25, "attention": 1.25}
        )
        self.assertEqual(phase["standalone_dense_ms"], 4)
        self.assertEqual(phase["samples"][0]["intervals"], 4)
        self.assertAlmostEqual(sum(phase["percent"].values()), 100)
        for broken in (
            lines[:-1],
            lines + [lines[1]],
            lines[:-1] + [lines[-1].replace("4.0", "nan")],
            lines[1:],
        ):
            with self.assertRaises(ValueError):
                profile_components.report(broken)


class Schedules(TestCase):
    def test_reduction_order(self):
        # A physical lane now reads the next contiguous 8-element group.
        # Its subtotal must return to the original lane before simd_sum.
        for blocks in (4, 5, 6, 8, 16):
            physical = [
                [(b, i % 8) for b in range(i // 8, blocks, 4)] for i in range(32)
            ]
            for i in range(32):
                self.assertEqual(
                    physical[i // 4 + 8 * (i % 4)],
                    [(b, i // 4) for b in range(i % 4, blocks, 4)],
                )
            self.assertEqual(
                Counter(pair for lane in physical for pair in lane),
                Counter((b, i) for i in range(8) for b in range(blocks)),
            )

    def test_sibling_schedule(self):
        for rows in (2, 4):
            for width in (4, 8):
                m = rows * 2 * 7
                visits = Counter()
                for x in range(m // (2 * rows)):
                    for y in range(width // 2):
                        for group in range(2):
                            for r in range(rows):
                                for c in range(2):
                                    visits[
                                        (2 * x + y % 2) * rows + r,
                                        (y // 2) * 4 + 2 * group + c,
                                    ] += 1
                self.assertEqual(
                    visits, Counter((r, c) for r in range(m) for c in range(width))
                )

    def test_band_and_partial_tiles(self):
        # Remaining groups in the last band are independent of the width.
        for mt in (4, 5, 9, 96):
            for nt in range(4, 25):
                visits = Counter()
                for x in range(mt):
                    for y in range(nt):
                        span = min(4, nt - (y // 4) * 4)
                        linear = (y % 4) * mt + x
                        visits[linear // span, (y // 4) * 4 + linear % span] += 1
                self.assertEqual(
                    visits, Counter((x, y) for x in range(mt) for y in range(nt))
                )
        for dim in (512, 513, 777, 1088, 2044, 8256):
            packed = [
                base + r
                for base in range(0, dim, 128)
                for r in range(min(128, dim - base))
            ]
            self.assertEqual(packed, list(range(dim)))

    def test_dispatch_guards(self):
        for builder in (build_q5_lanes, build_q5_tiles):
            src = {}
            self.assertIs(builder.apply(src, "control"), src)
            with self.assertRaises(ValueError):
                builder.apply(src, "unknown")
        check_q5_tiles("control", "", transfer=True)
        with self.assertRaises(ValueError):
            check_q5_tiles("densefinal", "", transfer=True)
        with self.assertRaises(ValueError):
            check_q5_tiles("control", "MP_EDGE 2048 12288 2044", transfer=False)
        with self.assertRaises(ValueError):
            check_q5_tiles(
                "control", "loaded kernel_mul_mv_q5_K_f32_reuse_nsg=2", transfer=True
            )


class Observations(TestCase):
    def test_full_runs(self):
        root = Path(__file__).resolve().parents[1] / "evidence" / "engine"
        data = json.loads((root / "components.json").read_text())
        prior = json.loads((root / "joint-experts.json").read_text())
        self.assertEqual(data["model_sha256"], prior["model_sha256"])
        rows = data["long"]
        self.assertEqual(
            [r["stats"]["prompt_n"] for r in data["repeated_controls"]], [32768, 16384]
        )
        for repeat in data["repeated_controls"]:
            before = next(
                x
                for x in rows
                if x["mode"] == "control"
                and x["stats"]["prompt_n"] == repeat["stats"]["prompt_n"]
            )
            check_pair(before, repeat)
            self.assertEqual(before["manifest"], repeat["manifest"])
        self.assertEqual(
            data["screens"]["q5-repeat"]["metal_sha256"],
            data["screens"]["q5-transfer"]["metal_sha256"],
        )
        self.assertEqual(
            Counter((r["mode"], r["stats"]["prompt_n"]) for r in rows),
            Counter(
                (m, n)
                for n in (16384, 32768)
                for m in ("control", "pair4", "reorder4", "densefinal")
            ),
        )
        for r in rows:
            n = r["stats"]["prompt_n"]
            check_pair(next(p for p in prior["long"] if p["stats"]["prompt_n"] == n), r)
            expected = data["screens"][
                "q5-transfer" if r["mode"] == "densefinal" else "q5-lanes"
            ]["metal_sha256"][r["mode"]]
            self.assertEqual(r["manifest"][METAL], expected)
            for k, v in r["manifest"].items():
                if k != METAL:
                    self.assertEqual(v, rows[0]["manifest"][k])
        for key in ("control_profile", "tiles_profile"):
            profile = data[key]
            check_pair(rows[0], profile["audit"])
            for phase in ("prompt/2048", "verification/4", "draft_step/1"):
                group = profile["phases"][phase]
                self.assertEqual(len(group["samples"]), 4)
                self.assertAlmostEqual(sum(group["percent"].values()), 100)
                self.assertAlmostEqual(
                    sum(group["components_ms"].values()), group["mean_ms"]
                )
                self.assertGreater(group["standalone_dense_ms"], 0)
                for sample in group["samples"]:
                    self.assertAlmostEqual(
                        sum(sample["components_ms"].values()), sample["ms"]
                    )
        for key, probe in data["screens"].items():
            self.assertEqual(probe["failures"], {})
            self.assertEqual(set(probe["median_ms"]), set(probe["metal_sha256"]))
            for mode, samples in probe["samples_ms"].items():
                self.assertEqual(len(samples), probe["rounds"])
                self.assertGreaterEqual(len(samples), 2)
                for sample in samples:
                    self.assertEqual(set(sample), set(probe["outputs"]))
        for a, b in (("q5-lanes", "q5-widths"), ("q5-edges", "q5-pitches")):
            self.assertEqual(
                data["screens"][a]["outputs"], data["screens"][b]["outputs"]
            )
        self.assertEqual(set(data["transfer"]), {"q25", "q35", "smol"})
        for name, model in data["transfer"].items():
            for key in ("tiled", "diverse"):
                self.assertEqual(
                    set(model[key]), {"structured", "code", "multilingual"}
                )
                for case, r in model[key].items():
                    for field in ("input_sha256", "output_sha256", "scores_sha256"):
                        self.assertEqual(r[field], prior["transfer"][name][case][field])
            for case in model["cases"].values():
                self.assertEqual(len(case["pairs"]), 5)
