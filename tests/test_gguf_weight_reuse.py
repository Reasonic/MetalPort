"""Check token and row coverage, dispatch guards and full-model evidence."""

from collections import Counter
import json
from pathlib import Path
from random import Random
from unittest import TestCase
from unittest.mock import patch

from validation.gguf import (
    build_engine,
    build_verify_down,
    build_verify_experts,
    build_verify_q5,
    build_verify_stream,
)
from validation.gguf.build_verify_q5 import DEVICE, MV, MV_PIPELINE


class Scheduling(TestCase):
    def test_pair_dispatch_is_explicit_and_guarded(self):
        name = "kernel_mul_mv_q5_K_f32_tokens"
        shader = f"""template<int rows>
void {name}_impl() {{}}
[[host_name("{name}")]]
kernel void {name}() {{
    {name}_impl<N_R0_Q5_K, args_t>();
}}"""
        raw = {MV: "", DEVICE: MV_PIPELINE}
        with (
            patch.object(build_engine, "shared_sources", return_value=raw),
            patch.object(
                build_verify_q5, "vector_kernel", return_value=shader
            ) as vector,
        ):
            transform = build_engine.VERIFICATION["q5-q6-q8"][1]
            src = transform({}, "q5four")
            vector.assert_called_once_with("", "q5_K", 2)
        self.assertIn("kernel_mul_mv_q5_K_f32_reuse_impl<4,", src[MV])
        self.assertNotIn("packed_uchar4", src[MV])
        for guard in (
            "verify_width == ne11",
            "ne11 == 4 || ne11 == 8",
            "GGML_OP_MUL_MAT",
            "ne00 % 256 == 0",
            "ne01 % (4*2) == 0",
            "ne12 == 1 && ne13 == 1",
            "ggml_is_contiguous(op->src[0])",
            "nb[0] == sizeof(float)",
            "nr1 = 2",
            "nsg = 2",
        ):
            self.assertIn(guard, src[DEVICE])

    def test_unknown_schedule(self):
        for module in (
            build_verify_down,
            build_verify_experts,
            build_verify_q5,
            build_verify_stream,
        ):
            self.assertEqual(module.apply({}, "control"), {})
            with self.assertRaises(ValueError):
                module.apply({}, "unknown")

    def test_expert_quarter_assignment(self):
        # Each active route requires four row groups. Check every write,
        # including odd leftovers, same-token repeats and masked slots.
        rng = Random(2093)
        patterns = [list(range(32)), [1] * 32, list(range(8)) * 4, [-1] * 32]
        for limit in (2, 5, 8, 13, 32):
            patterns.extend(
                [rng.randrange(-1, limit) for _ in range(32)] for _ in range(24)
            )
        for ids in patterns:
            for quad in (False, True):
                writes = Counter()
                for slot, expert in enumerate(ids):
                    if expert < 0:
                        continue
                    matches = [i for i, v in enumerate(ids) if v == expert]
                    rank = matches.index(slot)
                    partner = rank ^ 1
                    paired = partner < len(matches)
                    for sg in range(2):
                        if quad and len(matches) == 4:
                            for other in matches[-2:] if sg else matches[:2]:
                                writes[other, rank] += 1
                        elif paired and not quad:
                            for other in (slot, matches[partner]):
                                writes[other, 2 * (rank % 2) + sg] += 1
                        else:
                            dest = matches[partner] if paired and sg else slot
                            for half in range(2):
                                writes[
                                    dest, 2 * (rank % 2 if paired else sg) + half
                                ] += 1
                self.assertEqual(
                    writes,
                    Counter(
                        (i, r) for i, v in enumerate(ids) if v >= 0 for r in range(4)
                    ),
                )


class ModelEvidence(TestCase):
    def test_fresh_score_audits_and_recovery(self):
        directory = Path(__file__).resolve().parents[1] / "evidence" / "engine"
        report = json.loads((directory / "weight-reuse.json").read_text())
        baseline = json.loads((directory / "reuse-and-depth.json").read_text())
        runs = report["long"]
        self.assertEqual(
            [(r["stats"]["prompt_n"], r["mode"]) for r in runs],
            [
                (16384, "pair4"),
                (16384, "control"),
                (32768, "control"),
                (32768, "pair4"),
            ],
        )
        for run in runs:
            case = "orders" if run["stats"]["prompt_n"] == 16384 else "code"
            ref = baseline["reused"][case]["results"]
            for key in ("input_sha256", "tokens_sha256", "scores_sha256"):
                self.assertEqual(run[key], ref[key])
            self.assertEqual(run["output_sha256"], ref["text_sha256"])
            self.assertEqual(run["stats"]["cache_n"], 0)
            for key in ("draft_n", "accepted_n", "rejections", "widths", "prompt_ends"):
                self.assertEqual(run["stats"][key], ref["requests"][0][key])
            if run["mode"] == "pair4":
                self.assertEqual(
                    run["manifest"]["libggml-metal.1.dylib"],
                    report["screens"]["q5"]["metal_sha256"]["pair4"],
                )
        self.assertEqual(len(report["transfer"]), 3)
        earlier = json.loads((directory / "short-verification.json").read_text())[
            "transfer"
        ]
        for name, model in report["transfer"].items():
            old = earlier[name]
            self.assertEqual(
                model["forced"]["direct_scores_sha256"],
                old["combined_forced_rejections"]["direct_scores_sha256"],
            )
            for key, row in model["diverse"].items():
                for digest in ("input_sha256", "output_sha256", "scores_sha256"):
                    self.assertEqual(row[digest], old["diverse"][key][digest])
            self.assertEqual(len(model["diverse"]), 3)
            trials = model["forced"]["synthetic"]
            self.assertEqual(
                sorted(t["reject_at"] for t in trials if t["reject_at"]),
                list(range(1, 8)),
            )
            for trial in trials:
                if trial["reject_at"]:
                    self.assertEqual(
                        trial["scores_sha256"], model["forced"]["direct_scores_sha256"]
                    )
            for case in model["timing"]["cases"].values():
                self.assertEqual(len(case["pairs"]), 5)
