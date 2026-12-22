"""Check route ownership, capacity boundaries and strict evidence requirements."""

from collections import Counter
import unittest
from unittest.mock import patch

from validation.gguf import build_expert_banks as banks, build_prompt_reuse as prompt
from validation.gguf import expert_report


def assignments(ids, groups):
    for slot, expert in enumerate(ids):
        if expert < 0:
            continue
        bits = sum(1 << i for i, x in enumerate(ids) if x == expert)
        bit = 1 << slot
        before = bits & (bit - 1)
        after = bits & ~(bit | (bit - 1))
        odd = before.bit_count() % 2
        paired = odd or after
        for sg in range(groups):
            dest = slot
            if paired and sg % 2:
                dest = (
                    before.bit_length() - 1
                    if odd
                    else (after & -after).bit_length() - 1
                )
            row = (sg // 2) * 2 + odd if paired else sg
            yield dest, row, expert


class ExpertReuseTests(unittest.TestCase):
    def test_ownership_of_repeated_and_missing_experts(self):
        for count in range(33):
            ids = [i if i % 5 else -1 for i in range(32)]
            for i in range(count):
                ids[(i * 13 + 31) % 32] = 255
            for groups in (2, 4, 8):
                expected = [
                    (i, g, x)
                    for i, x in enumerate(ids)
                    if x >= 0
                    for g in range(groups)
                ]
                self.assertEqual(Counter(assignments(ids, groups)), Counter(expected))

    def test_prompt_capacity(self):
        for width in (80, 96, 128):
            for n in range(1, 321):
                tiles = [min(n - i, 64) for i in range(0, n, 64)]
                joined = []
                for j, rows in enumerate(tiles):
                    if j == 1 and rows + 64 <= width:
                        continue
                    if j == 0 and len(tiles) > 1 and tiles[1] + 64 <= width:
                        rows += tiles[1]
                    self.assertLessEqual(rows, width)
                    joined.extend(range(j * 64, j * 64 + rows))
                self.assertEqual(joined, list(range(n)))

    def test_unknown_schedules(self):
        for module in (banks, prompt):
            with self.assertRaises(ValueError):
                module.patch_sources({}, "not_a_mode")

    def test_checkpoint_equality(self):
        states = {k: dict(size=64, sha256=str(k)) for k in (0, 1, 3, 6, 1023)}
        trial = dict(
            input_sha256="in",
            model_sha256=["model"],
            metal_sha256="new",
            all_logits_bitwise=True,
            diagnostic=dict(width=4, forced=3, states=states, logits_sha256="logits"),
        )
        base = {
            **trial,
            "metal_sha256": "old",
            "diagnostic": {
                **trial["diagnostic"],
                "states": {str(k): v for k, v in states.items()},
            },
        }
        expert_report.compare_states(trial, [base])
        self.assertEqual(trial["matching_state_positions"], [0, 1, 3, 6, 1023])
        for k in states:
            other = {
                **trial,
                "diagnostic": {
                    **trial["diagnostic"],
                    "states": {**states, k: dict(size=64, sha256="changed")},
                },
            }
            with self.assertRaises(ValueError):
                expert_report.compare_states(other, [base])

    def test_evidence(self):
        with self.assertRaises(ValueError):
            expert_report.summarize(dict(failures={"eight": "changed"}), [], [])
        with self.assertRaises(ValueError):
            expert_report.summarize(
                dict(failures={}, rounds=2, metal_sha256={"eight": "one"}),
                [dict(metal_sha256="other")],
                [(None, None)],
            )

    def test_requires_unchanged_prompt_coverage(self):
        from pathlib import Path

        with (
            patch.object(
                expert_report,
                "read_pair",
                return_value={
                    "control": {"metal_sha256": "control"},
                    "candidate": {"metal_sha256": "candidate"},
                },
            ),
            patch.object(Path, "read_text", return_value=""),
            patch.object(
                expert_report,
                "coverage",
                side_effect=[
                    dict(convolutions={"large": 2}),
                    dict(convolutions={"large": 1}),
                ],
            ),
        ):
            with self.assertRaisesRegex(ValueError, "Different prompt"):
                expert_report.pair(Path("a"), Path("b"), "control", "candidate")
