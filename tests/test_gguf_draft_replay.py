"""Regression checks for zero-output replay and four-column verification."""

import unittest
from unittest.mock import patch

from validation.gguf import (
    build_split_paths,
    build_verify_teams,
    glu_report,
    replay_prune_report,
    screen_schedules,
)


class DraftReplayTests(unittest.TestCase):
    def test_independent_choices(self):
        with patch.object(build_split_paths, "compose") as compose:
            for mode, expert, dense in (
                ("eight", False, False),
                ("expert", True, False),
                ("dense", False, True),
                ("selected", True, True),
            ):
                build_split_paths.patch_sources({}, mode)
                compose.assert_called_with({}, expert=expert, dense=dense)
        for module in (build_split_paths, build_verify_teams):
            with self.assertRaises(ValueError):
                module.patch_sources({}, "unknown")

    def test_zero_output_only(self):
        check = replay_prune_report.replay_trace
        prefix = "new prompt,\n"
        long = prefix + "MP_REPLAY_BUILD 3 2044 0\nMP_REPLAY_BUILD 3 2048 0\n"
        both = long.replace("BUILD 3", "BUILD 4") + "MP_REPLAY_BUILD 4 4 0\n"
        self.assertEqual(check(prefix, "off"), {})
        self.assertEqual(check(long, "cache")["2048"], 1)
        self.assertEqual(check(both, "all")["4"], 1)
        for mode, log in (
            ("cache", long + "MP_REPLAY_BUILD 3 1 0\n"),
            ("cache", long.replace("2048 0", "2048 1")),
            ("all", both.replace("4 4 0", "4 5 0")),
            ("all", both.replace("4 4 0", "4 4 1")),
            ("all", long.replace("BUILD 3", "BUILD 4")),
            ("off", long),
            ("cache", prefix),
            ("cache", prefix + long),
        ):
            with self.assertRaises(ValueError):
                check(log, mode)

    def test_cache_only_keeps_targets_and_writes(self):
        log = "MP_DOWN_STEP 512 2048 8 1\n" * 80
        for width, end in ((2044, 2048), (2048, 4096)):
            log += f"MP_PROMPT_HEADS {width} {end} 16 2 2051 1\n" * 10
            log += f"MP_DENSE_STEP 2048 12288 {width} 8192\n" * 30
            log += f"MP_DENSE_STEP 2048 512 {width} 8192\n" * 2
            log += f"MP_DENSE_STEP 4096 2048 {width * 4} 8192\n"
            log += f"MP_DENSE_STEP 8192 260 {width} 8192\n"

        def check(trace, stage="all", dense=False):
            return glu_report.block_coverage(
                trace,
                4096,
                {"4": 1},
                fused=True,
                server=True,
                dense_enabled=dense,
                replay=stage,
            )

        self.assertEqual(check(log)["q5_calls"], 68)
        self.assertEqual(
            check(log.replace("8192\n", "9216\n"), dense=True)["down_calls"], 80
        )
        for bad in (
            log.replace(" 512 ", " 513 ", 1),
            log + "MP_PROMPT_HEADS 2048 4096 16 2 2051 1\n",
            log.replace(" 260 ", " 261 ", 1),
        ):
            with self.assertRaises(ValueError):
                check(bad)
        with self.assertRaises(ValueError):
            check(log, "off")
        with self.assertRaises(ValueError):
            check(log, dense=True)

    def test_verification_coverage(self):
        log = (
            "".join(
                "MP_Q6_TARGET " + shape + " 0\n"
                for shape in ("2048 248320 4", "1024 8192 4", "1024 8192 8")
            )
            * 81
        )
        load = "loaded kernel_mul_mv_q6_K_f32_tokens_team_nsg=2\n"
        check = screen_schedules.check_teams
        check("expert", log)
        check("q6one", log + load)
        for mode, trace in (
            ("q6one", log),
            ("q5two", log + load),
            ("expert", log + load),
            ("expert", log.replace("4 0", "4 65536", 1)),
            ("expert", log + log),
        ):
            with self.assertRaises(ValueError):
                check(mode, trace)

    def test_changed_draft_acceptance_rejected(self):
        row = dict(
            profile="p",
            graph_widths={"4": 2},
            draft_head_calls=6,
            draft_head_shapes=[[65536, 248320]],
            draft_rows_requested=65536,
            draft_start=0,
            sample=dict(draft_n=6, draft_n_accepted=3, predicted_n=12),
        )
        with patch.object(replay_prune_report.draft_report, "check"):
            replay_prune_report.verify_pair(row, row)
            with self.assertRaises(ValueError):
                replay_prune_report.verify_pair(
                    dict(row, sample=dict(row["sample"], draft_n_accepted=2)), row
                )

    def test_saved_replay_growth_and_target_equivalence(self):
        import json
        from pathlib import Path
        from validation.gguf.expert_report import compare_states

        base = Path(__file__).resolve().parents[1] / "evidence" / "qwen4"
        report = json.loads((base / "verification-draft-replay.json").read_text())
        states = json.loads((base / "verification-replay-scores.json").read_text())
        direct = json.loads((base / "verification-logits.json").read_text())
        cases = {row["prompt_n"]: row for row in direct["checks"]}
        self.assertEqual(len(report["target_audits"]), 2)
        self.assertEqual(len(report["replay"]), 3)
        for trial, n in zip(report["replay"], (4096, 16384, 32768)):
            with self.subTest(prompt=n):
                before = trial["off"]
                after = trial["all"]
                batches = n // 2048
                for stage, result in trial.items():
                    row = result["trial"]
                    replay_prune_report.verify_pair(row, before["trial"])
                    self.assertEqual(row["sample"]["prompt_n"], n)
                    self.assertEqual(row["model_sha256"], direct["model_sha256"])
                    self.assertEqual(result["targets"], before["targets"])
                    if n in cases:
                        self.assertEqual(row["input_sha256"], cases[n]["input_sha256"])
                        for key in ("tokens_sha256", "output_sha256"):
                            self.assertEqual(row["sample"][key], cases[n][key])
                self.assertEqual(before["q5_calls"] - after["q5_calls"], 6 * batches)
                self.assertEqual(after["attention_calls"], 10 * batches)
                self.assertEqual(before["attention_calls"], 11 * batches)
                self.assertGreater(after["graph_builds"]["4"], 0)
                if n > 4096:
                    self.assertGreater(after["graph_builds"]["2048"], 1)
        for audit in report["target_audits"]:
            compare_states(audit, states)
            self.assertTrue(audit["all_logits_bitwise"])
            self.assertEqual(
                audit["diagnostic"]["logits_sha256"],
                cases[audit["prompt_n"]]["checks"]["direct"]["logits_sha256"],
            )

    def test_verifier_screen_requires_same_binary_and_complete_rounds(self):
        import json
        from pathlib import Path
        from validation.gguf.verify_teams_report import check_screen

        base = Path(__file__).resolve().parents[1] / "evidence" / "qwen4"
        record = json.loads((base / "verification-teams.json").read_text())
        binary = record["metal_sha256"]["q5four"]
        check_screen(record, binary)
        with self.assertRaises(ValueError):
            check_screen(record, record["metal_sha256"]["expert"])
        with self.assertRaises(ValueError):
            check_screen(dict(record, failures={"q5team": "changed output"}), binary)
        record["samples_ms"]["q6one"].pop()
        with self.assertRaises(ValueError):
            check_screen(record, binary)

    def test_live_four_row_evidence_matches_screen_and_direct_scores(self):
        import json
        from pathlib import Path
        from metalport.gguf import backend
        from validation.gguf.tiled_report import compare
        from validation.gguf.verify_teams_report import check_screen

        base = Path(__file__).resolve().parents[1] / "evidence" / "qwen4"
        screen = base / "verification-teams.json"
        live = json.loads((base / "verification-four-row.json").read_text())
        replay = json.loads((base / "verification-draft-replay.json").read_text())
        self.assertEqual(backend.sha(screen), live["screen_sha256"])
        self.assertEqual(len(live["results"]), 2)
        for result, baseline, audit in zip(
            live["results"], replay["replay"][1:], replay["target_audits"]
        ):
            self.assertTrue(result["q5_pipeline_loaded"])
            self.assertEqual(result["control"], baseline["all"])
            candidate = result["candidate"]["trial"]
            compare(result["control"]["trial"], candidate)
            check_screen(json.loads(screen.read_text()), candidate["metal_sha256"])
            target = result["target_audit"]
            self.assertEqual(target["metal_sha256"], candidate["metal_sha256"])
            self.assertEqual(
                target["diagnostic"]["logits_sha256"], audit["direct_logits_sha256"]
            )
            self.assertEqual(
                target["diagnostic"]["states"], audit["diagnostic"]["states"]
            )
