"""Target-only measurements cannot count failed rollbacks as speedups."""

import json
import tempfile
import unittest
from pathlib import Path

from metalport.gguf import backend, orders
from validation.gguf.verification_fixture import prompt_batches
from validation.gguf.verify_blocks import verify_boundaries
from validation.gguf.verify_blocks import SCHEDULE, WIDTHS, summarize, validate_control


def trial(w):
    return dict(
        width=abs(w),
        forced=-w - 1 if w < 0 else 0,
        post_first=191,
        cycles={
            1: 191,
            2: 96,
            3: 64,
            4: 48,
            6: 32,
            8: 24,
            -2: 96,
            -3: 65,
            -4: 50,
            -6: 35,
            -8: 28,
        }[w],
        first_mismatch_1based=0,
        peak_rss_bytes=1000,
        prompt_ms=200,
        decode_ms=1910,
        select_ms=10,
        sync_ms=1800,
        dispatch_ms=90,
        commit_ms=1,
    )


class VerificationTests(unittest.TestCase):
    def test_checkpoint_tail_must_match(self):
        text = "\n".join(
            f"cached n_tokens = {i}, memory_seq_rm [{i}, end)"
            for i in (0, 4096, 8192, 12288, 14332, 16380)
        )
        actual = prompt_batches(text, 16384)
        self.assertEqual(actual[-3:], [14332, 16380, 16384])
        saved = dict(prompt_ends=actual)
        verify_boundaries([saved, saved], [saved])
        for trial in ({}, dict(prompt_ends=[4096, 8192, 12288, 16384])):
            with self.assertRaises(ValueError):
                verify_boundaries([saved, saved], [saved, trial])
        for broken in ("", text + text, text.replace("4096,", "4097,")):
            with self.assertRaises(ValueError):
                prompt_batches(broken, 16384)

    def test_partial_tail_and_budget(self):
        rows = [trial(w) for w in SCHEDULE]
        result, failed = summarize(rows, 192)
        self.assertEqual(set(result), set(WIDTHS))
        self.assertEqual(failed, [])
        self.assertEqual(result[8]["target_only_tps"], 100)
        self.assertAlmostEqual(
            result[8]["headroom_ms_per_cycle_at_90"], (191 / 90 * 1000 - 1910) / 24
        )
        self.assertAlmostEqual(result[6]["post_first_per_cycle"], 191 / 32)

    def test_reject_mismatch_and_failed_repeat(self):
        rows = [trial(w) for w in SCHEDULE]
        rows[SCHEDULE.index(-8)]["first_mismatch_1based"] = 12
        rows[-1]["first_mismatch_1based"] = 192
        result, failed = summarize(rows, 192)
        self.assertEqual(failed, [-8, 4])
        self.assertEqual(set(result), {1, 2, 3, 6})

    def test_repeats_are_pooled_and_checked(self):
        rows = [trial(w) for w in SCHEDULE]
        extra = [trial(w) for w in (6, 8, 8, 6)]
        extra[1]["decode_ms"] = 2200
        extra[2]["decode_ms"] = 2400
        extra[3]["first_mismatch_1based"] = 45
        result, failed = summarize(rows, 192, extra)
        self.assertEqual(failed, [6])
        self.assertNotIn(6, result)
        self.assertEqual(result[8]["samples"], 3)
        self.assertAlmostEqual(result[8]["target_only_tps"], 191000 / 2200)
        with self.assertRaises(ValueError):
            summarize(rows, 192, extra[:2])

    def test_incomplete_or_invalid_sweep(self):
        for changes in (
            dict(cycles=0),
            dict(forced=1),
            dict(post_first=192),
            dict(select_ms=float("nan")),
            dict(sync_ms=2000),
            dict(audit_token=674),
            dict(clean_split=1),
            dict(direct_mask=31),
        ):
            rows = [trial(w) for w in SCHEDULE]
            rows[0].update(changes)
            with self.assertRaises(ValueError):
                summarize(rows, 192)
        with self.assertRaises(ValueError):
            summarize([], 192)

    def test_control_checks_actual_ids(self):
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            control = dict(
                profile=backend.PROFILE,
                server_sha256=backend.SERVER,
                context=2050,
                input_sha256=orders.digest([2, 3]),
                sample=dict(
                    prompt_n=2,
                    predicted_n=2,
                    cache_n=0,
                    draft_n=0,
                    tokens_sha256=orders.digest([4, 5]),
                ),
            )
            (root / "control.json").write_text(json.dumps(control))
            (root / "ids.txt").write_text("2 2 2 3 4 5")
            self.assertEqual(validate_control(root), control)
            (root / "ids.txt").write_text("2 2 2 3 5 4")
            with self.assertRaises(ValueError):
                validate_control(root)


class StateDiagnostics(unittest.TestCase):
    def test_all_rejection_positions_and_mismatch(self):
        from validation.gguf.verify_state import diagnostic

        row = dict(trial(-8), audit_token=100, prompt_ends=[2048], clean_split=0)
        checkpoints = [
            f"MP_STATE {n} 32 {'a' * 64}" for n in [0, 1, 3, 6, 10, 15, 21, 28, 191]
        ]
        decisions = [f"MP_DECISION {n} 3 10 10 0.15 1" for n in (99, 100, 101)]

        def parse(records):
            return diagnostic(row, "\n".join(records), [2048], 192, 100, 8, True)

        self.assertEqual(len(parse(checkpoints + decisions)["states"]), 9)
        for bad in (checkpoints[1:], checkpoints[::-1], checkpoints + checkpoints):
            with self.assertRaises(ValueError):
                parse(bad + decisions)
        row["first_mismatch_1based"] = 65
        with self.assertRaises(ValueError):
            parse(checkpoints + decisions)
        changed = parse(checkpoints + ["MP_DECISION 65 1 10 9.9 0.1 0", *decisions])
        self.assertFalse(changed["decisions"][65]["exact"])
        self.assertNotIn("decode_ms", changed)

    def test_full_distribution_digest_requires_all_steps(self):
        from validation.gguf.verify_state import diagnostic

        row = dict(trial(1), audit_token=2, prompt_ends=[10], clean_split=0)
        records = [
            f"MP_STATE 0 32 {'a' * 64}",
            "MP_DECISION 2 0 6 6 0.4 1",
            "MP_DECISION 3 0 7 7 0.1 1",
            f"MP_STATE 191 32 {'b' * 64}",
        ]

        def parse(tail):
            return diagnostic(row, "\n".join(records + tail), [10], 192, 2, 1)

        good = f"MP_LOGITS 192 1000 {'c' * 64}"
        self.assertEqual(parse([good])["logits_sha256"], "c" * 64)
        for bad in [[good, good], [good.replace("192", "191")], [good[:-1]]]:
            with self.assertRaises(ValueError):
                parse(bad)

    def test_actual_server_output(self):
        from validation.gguf.check_verified_mtp import first_difference

        self.assertEqual(first_difference([4, 3, 2], [4, 3, 2]), 0)
        self.assertEqual(first_difference([4, 3, 2], [4, 2, 3]), 2)
        for seq in ([], [4], [4, 3, 2, 1]):
            with self.assertRaises(ValueError):
                first_difference([4, 3, 2], seq)

    def test_saved_logit_evidence_covers_both_workloads(self):
        from validation.gguf.verify_blocks import check_trial

        base = Path(__file__).resolve().parents[1] / "evidence" / "qwen4"
        evidence = json.loads((base / "verification-logits.json").read_text())
        self.assertEqual([r["prompt_n"] for r in evidence["checks"]], [16384, 32768])
        for case in evidence["checks"]:
            n = case["prompt_n"]
            original = json.loads(
                (base / f"verification-state{n // 1024}.json").read_text()
            )
            for key in (
                "prompt_ends",
                "tokens_sha256",
                "input_sha256",
                "output_sha256",
            ):
                self.assertEqual(case[key], original[key])
            self.assertEqual(original["model_sha256"], evidence["model_sha256"])
            self.assertEqual(original["metal_sha256"], case["direct_metal_sha256"])
            direct = case["checks"]["direct"]
            self.assertRegex(direct["logits_sha256"], "^[a-f0-9]{64}$")
            for key, width, forced in (
                ("direct", 1, 0),
                ("block", 8, 0),
                ("reject", 8, 7),
            ):
                trial = case["checks"][key]
                self.assertEqual(trial["logits_sha256"], direct["logits_sha256"])
                self.assertEqual(trial["vocab"], 248320)
                self.assertEqual(trial["first_mismatch_1based"], 0)
                self.assertEqual((trial["width"], trial["forced"]), (width, forced))
                self.assertIn("1023", trial["states"])
                self.assertEqual(len(trial["states"]), 2 + forced)
            self.assertTrue(check_trial(case["clean_trial"], 8, 1024, direct_mask=31))
            self.assertEqual(case["clean_trial"]["prompt_ends"], case["prompt_ends"])

    def test_saved_server_evidence_is_actual_generation(self):
        base = Path(__file__).resolve().parents[1] / "evidence" / "qwen4"
        results = json.loads((base / "verification-server.json").read_text())["results"]
        direct = json.loads((base / "verification-logits.json").read_text())
        for mode in ("scalar", "q8pair"):
            for case in direct["checks"]:
                row = results[f"{mode}-{case['prompt_n'] // 1024}"]
                self.assertEqual(row["model_sha256"], direct["model_sha256"])
                self.assertEqual(row["input_sha256"], case["input_sha256"])
                self.assertTrue(row["graph_widths"])
                self.assertEqual(row["first_mismatch_1based"], 0)
                sample = row["sample"]
                self.assertEqual(sample["cache_n"], 0)
                self.assertEqual(sample["predicted_n"], 1024)
                self.assertGreater(sample["draft_n_accepted"], 0)
                for k in ("tokens_sha256", "output_sha256"):
                    self.assertEqual(sample[k], case[k])
