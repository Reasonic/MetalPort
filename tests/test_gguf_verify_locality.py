"""Guards for shape-selected verification and matched whole-request comparisons."""

import unittest
from unittest.mock import Mock
from validation.gguf import (
    build_verify_depths,
    build_verify_locality,
    compare_verifiers,
)
from validation.gguf.build_short_q6 import HEADER, HOST, DEVICE, MV_PIPELINE, apply


class ShortProjectionTests(unittest.TestCase):
    def test_explicit_graph_width_and_layout(self):
        name = "ggml_metal_library_get_pipeline_mul_mv"
        raw = {
            HEADER: name
            + "            (ggml_metal_library_t lib, const struct ggml_tensor * op);",
            HOST: name + "(lib, op);",
            DEVICE: name
            + "(ggml_metal_library_t lib, const ggml_tensor * op) {\n"
            + MV_PIPELINE
            + "\n}",
        }
        src = apply(raw)
        self.assertIn("ctx->mp_verify_width", src[HOST])
        for flag in (
            "verify_width == ne11",
            "ne11 == 4 || ne11 == 8",
            "ne00 % 256 == 0",
            "ne01 % (nr0*nsg) == 0",
            "ne12 == 1 && ne13 == 1",
            "nr1 == 1",
            "ggml_is_contiguous(op->src[0])",
            "nb[0] == sizeof(float)",
        ):
            self.assertIn(flag, src[DEVICE])
        self.assertNotIn("qwen", src[DEVICE].lower())
        with self.assertRaises(ValueError):
            apply(src)

    def test_bijection_for_scheduled_columns(self):
        # Every row group must see each of the four token columns once.
        for groups, team in ((2, False), (4, False), (4, True)):
            for gx in (1, 3, 16):
                seen = []
                for y in range(4):
                    for x in range(gx):
                        for sg in range(groups):
                            slot = y * gx + x
                            seen.append(
                                (slot // 4, sg, slot % 4)
                                if team
                                else (slot // 4, slot % 4, sg)
                            )
                expected = [
                    (x, y, sg)
                    for x in range(gx)
                    for y in range(4)
                    for sg in range(groups)
                ]
                self.assertCountEqual(seen, expected)

    def test_reject_unknown_depth(self):
        with self.assertRaises(ValueError):
            build_verify_depths.patch_sources({}, "new")
        self.assertEqual(build_verify_locality.MODES[0], "baseline")


class MatchedRequests(unittest.TestCase):
    @staticmethod
    def worker(**changes):
        mock = Mock()

        def generate(ids, *, predictor, audit, max_tokens):
            stats = dict(
                predictor=predictor,
                prompt_n=1,
                cache_n=0,
                accepted_n=2,
                draft_n=3,
                widths={"4": 1},
                rejections=1,
                prompt_ends=[1],
            )
            stats.update(changes)
            return dict(
                input_ids=ids,
                tokens=[2] * max_tokens,
                text="ok",
                stats=stats,
                scores_sha256="same" if audit else None,
            )

        mock.generate_ids.side_effect = generate
        return mock

    def test_reject_changed_work(self):
        ref = ([1], [2] * 5, "ok")
        for diff in (
            dict(cache_n=1),
            dict(draft_n=0),
            dict(accepted_n=1),
            dict(widths={"1": 4}),
        ):
            with self.assertRaises(ValueError):
                compare_verifiers.trial(self.worker(), self.worker(**diff), ref, 1)

    def test_order_and_audit(self):
        report = compare_verifiers.trial(
            self.worker(), self.worker(), ([1], [2] * 5, "ok"), 2
        )
        self.assertEqual(
            [list(pair)[0] for pair in report["pairs"]], ["control", "candidate"]
        )
        self.assertEqual(report["scores_sha256"], "same")
        self.assertFalse(report["summary"]["clears_timing_gate"])


class BuildOptions(unittest.TestCase):
    def test_build_modes_are_explicit(self):
        from validation.gguf import build_engine
        from inspect import signature

        self.assertEqual(
            signature(build_engine.build).parameters["verification"].default, "standard"
        )
        with self.assertRaisesRegex(ValueError, "verifier configuration"):
            build_engine.build(None, None, None, verification="fastest")
        self.assertNotIn(HEADER, build_engine.VERIFICATION["standard"][0])
        for choice in ("q6", "q6-q8"):
            self.assertIn(HEADER, build_engine.VERIFICATION[choice][0])

    def test_q8_single_barrier_and_bounds(self):
        from validation.gguf.build_verify_q8 import apply, MV

        name = "kernel_mul_mv_q8_0_f32_columns"
        original = f"""template<int NR0>
void {name}_impl() {{
    int col = tgpig.y*2;
    float sumf[2][NR0] = {{}};
    FOR_UNROLL (short c=0; c < 2; ++c) read();
    device float * dst_f32 = nullptr;
    FOR_UNROLL (short c=0; c < 2; ++c) reduce();
}}
[[host_name("{name}")]]
kernel void {name}() {{
    {name}_impl<N_R0_Q8_0, args_t>();
}}"""
        result = apply({DEVICE: MV_PIPELINE, MV: original}, "four")
        shader = result[MV][len(original) :]
        self.assertEqual(shader.count("threadgroup_barrier("), 1)
        for term in (
            "verify_width == ne11",
            "ne11 % 4 == 0",
            "nsg == 4",
            "ne01 % 2 == 0",
            "_columns_sync",
        ):
            self.assertIn(term, result[DEVICE])
        self.assertIn("tiisg < NSG ?", shader)
        self.assertIn("sumf[4][NR0]", shader)
        self.assertIn("tgpig.y*4", shader)


class VerificationEvidence(unittest.TestCase):
    def test_model_and_workload_checks(self):
        from pathlib import Path
        import json
        from metalport.gguf.engine_benchmark import summarize

        folder = Path(__file__).resolve().parents[1] / "evidence" / "engine"
        original = json.loads((folder / "m5.json").read_text())
        report = json.loads((folder / "short-verification.json").read_text())
        self.assertEqual(report["controls"], original["qwen4"]["binaries"])
        self.assertEqual(
            report["screens"]["q8trial"]["metal_sha256"]["four"],
            report["metal_sha256"]["sync4"],
        )
        self.assertEqual(
            report["screens"]["depths"]["hashes"]["all"],
            report["metal_sha256"]["depths"],
        )
        self.assertEqual(len(report["combined"]), 2)
        self.assertEqual(len(report["general_q6"]), 4)
        for r in report["general_q6"] + report["narrow_q6"] + report["combined"]:
            ref = next(
                row
                for row in original["qwen4"]["runs"]
                if row["input_sha256"] == r["input_sha256"]
            )
            for key in ("scores_sha256", "tokens_sha256", "output_sha256"):
                self.assertEqual(r[key], ref[key])
            for key in ("prompt_ends", "draft_n", "accepted_n", "widths"):
                self.assertEqual(r["stats"][key], ref["stats"][key])
        self.assertEqual(len(report["transfer"]), 3)
        for records in report["transfer"].values():
            self.assertEqual(len(records["diverse"]), 3)
            for key, control in records["diverse"].items():
                for field in ("input_sha256", "output_sha256", "scores_sha256"):
                    self.assertEqual(
                        records["combined_diverse"][key][field], control[field]
                    )
            for build in ("paired", "combined_pairs"):
                for case in records[build]["cases"].values():
                    self.assertEqual(len(case["pairs"]), 5)
                    summary = summarize(
                        [
                            dict(direct=p["control"], candidate=p["candidate"])
                            for p in case["pairs"]
                        ]
                    )
                    summary["control_ms"] = summary.pop("direct_ms")
                    self.assertEqual(case["summary"], summary)
            trials = records["combined_forced_rejections"]["synthetic"]
            self.assertEqual(
                sorted(t["reject_at"] for t in trials if t["reject_at"]),
                list(range(1, 8)),
            )
