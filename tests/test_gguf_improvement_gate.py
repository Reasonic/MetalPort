"""Offline tests for the MetalPort improvement loop's evidence gate."""

from copy import deepcopy
import json
from unittest import TestCase

from metalport.gguf.engine import LIBS, WORKER
from validation.gguf.improvement_gate import GOLD, METAL, assess


class EvidenceGate(TestCase):
    def setUp(self):
        direct = {name: "a" * 64 for name in (*LIBS, WORKER)}
        candidate = {**direct, METAL: "b" * 64}
        self.pairs = []
        for ref in json.loads(GOLD.read_text())["checks"]:
            n = ref["prompt_n"]
            stats = dict(
                prompt_n=n,
                fresh_n=n,
                cache_n=0,
                predicted_n=1024,
                prompt_ends=ref["prompt_ends"],
                depth=3,
                draft_n=900,
                accepted_n=723,
                widths={"4": 300},
                rejections=100,
                fallback="",
                predictor="mtp",
            )
            for i in range(5):
                order = ["direct", "candidate"]
                if (i % 2) ^ (n == 32768):
                    order.reverse()
                pair = dict(order=order, round=i)
                for side, manifest, ms in (
                    ("direct", direct, 1000),
                    ("candidate", candidate, 950),
                ):
                    pair[side] = dict(
                        input_sha256=ref["input_sha256"],
                        output_sha256=ref["output_sha256"],
                        tokens_sha256=ref["tokens_sha256"],
                        scores_sha256=ref["checks"]["direct"]["logits_sha256"],
                        capabilities=dict(
                            architecture="qwen4exp",
                            plugin="qwen4-mtp",
                            max_depth=3,
                            load_ms=1 + i,
                        ),
                        gpu_selection=False,
                        mode=side,
                        manifest=manifest,
                        stats=dict(stats, wall_ms=ms + i),
                    )
                self.pairs.append(deepcopy(pair))

        self.transfer = []
        for shard in ("d", "e"):
            cases = {}
            for key, letter in (("copy", "a"), ("code", "b")):
                stats = dict(
                    prompt_n=512,
                    fresh_n=512,
                    cache_n=0,
                    predicted_n=64,
                    prompt_ends=[512],
                    draft_n=60,
                    accepted_n=43,
                    rejections=6,
                    depth=3,
                    widths={"4": 20},
                    fallback="",
                    predictor="lookup",
                )
                cases[key] = dict(
                    input_sha256=letter * 64,
                    output_sha256="d" * 64,
                    text_sha256="e" * 64,
                    scores_sha256="f" * 64,
                    pairs=[
                        dict(
                            control=dict(stats, request_ms=100 + i),
                            candidate=dict(stats, request_ms=99 + i),
                        )
                        for i in range(5)
                    ],
                )
            self.transfer.append(
                dict(
                    model_sha256=[shard * 64],
                    cases=cases,
                    builds=dict(control=direct, candidate=candidate),
                )
            )

        self.rollback = dict(
            manifest=candidate,
            capabilities=dict(max_depth=7),
            input_sha256="1" * 64,
            output_sha256="2" * 64,
            direct_scores_sha256="3" * 64,
            tokens=64,
            synthetic=[
                dict(
                    width=8,
                    reject_at=i,
                    scores_sha256="3" * 64,
                    stats=dict(
                        widths={"8": 8}, predicted_n=64, rejections=1, cache_n=0
                    ),
                )
                for i in range(1, 8)
            ],
        )

    def decision(self):
        result = assess(self.pairs, self.transfer, self.rollback)
        json.dumps(result, allow_nan=False)
        return result["decision"]

    def test_requires_all_evidence(self):
        self.assertEqual(self.decision(), "eligible")
        self.assertEqual(assess(self.pairs)["decision"], "incomplete")
        self.assertEqual(assess(self.pairs, self.transfer)["decision"], "incomplete")
        self.assertEqual(
            assess(self.pairs, self.transfer[:1], self.rollback)["decision"],
            "incomplete",
        )
        self.pairs.pop()
        self.assertEqual(self.decision(), "incomplete")

    def test_alternating_unique_rounds(self):
        self.pairs[1]["order"] = self.pairs[0]["order"]
        self.assertEqual(self.decision(), "reject")
        self.pairs[1]["order"] = self.pairs[0]["order"][::-1]
        self.pairs[1]["round"] = 0
        self.assertEqual(self.decision(), "reject")

    def test_no_work_or_identity_drift(self):
        for path, bad in [
            (("manifest", METAL), "c" * 64),
            (("capabilities", "plugin"), "other"),
            (("stats", "cache_n"), 1),
            (("stats", "depth"), 4),
            (("stats", "accepted_n"), 720),
            (("stats", "wall_ms"), float("nan")),
            (("stats", "wall_ms"), 0),
            (("stats", "wall_ms"), False),
            (("stats", "wall_ms"), float("inf")),
        ]:
            with self.subTest(path=path, bad=bad):
                pairs = deepcopy(self.pairs)
                pairs[2]["candidate"][path[0]][path[1]] = bad
                self.assertEqual(
                    assess(pairs, self.transfer, self.rollback)["decision"], "reject"
                )

    def test_quality_compares_with_pinned_reference(self):
        for k in ("input_sha256", "scores_sha256", "tokens_sha256", "output_sha256"):
            with self.subTest(k=k):
                pairs = deepcopy(self.pairs)
                for pair in pairs:
                    for side in ("direct", "candidate"):
                        pair[side][k] = "0" * 64
                self.assertEqual(
                    assess(pairs, self.transfer, self.rollback)["decision"], "reject"
                )

    def test_one_slow_or_noisy_workload_vetoes(self):
        for times in ([990] * 5, [800, 880, 950, 1000, 1030]):
            for pair, t in zip(self.pairs[5:], times, strict=True):
                pair["candidate"]["stats"]["wall_ms"] = t
            self.assertEqual(self.decision(), "reject")

    def test_transfer_does_not_trust_summary(self):
        case = self.transfer[0]["cases"]["code"]
        case["summary"] = dict(median_savings_pct=50)
        for pair in case["pairs"]:
            pair["candidate"]["request_ms"] = 120
        self.assertEqual(self.decision(), "reject")

    def test_needs_distinct_models_and_correct_build(self):
        self.transfer[0]["model_sha256"] = self.transfer[1]["model_sha256"]
        self.assertEqual(self.decision(), "reject")
        self.transfer[0]["model_sha256"] = ["d" * 64]
        self.transfer[0]["builds"]["candidate"] = {}
        self.assertEqual(self.decision(), "reject")

    def test_rollback_requires_each_position(self):
        trial = self.rollback["synthetic"].pop()
        self.assertEqual(self.decision(), "incomplete")
        trial["scores_sha256"] = "f" * 64
        self.rollback["synthetic"].append(trial)
        self.assertEqual(self.decision(), "reject")
        trial["scores_sha256"] = "3" * 64
        trial["stats"]["rejections"] = 0
        self.assertEqual(self.decision(), "reject")
