"""Verify routed row ownership, dense tile boundaries, and evidence gates."""

from collections import Counter
import unittest

from validation.gguf import (
    build_block_selected,
    build_dense_pitch,
    build_dense_reuse,
    build_down_rows,
    screen_schedules,
)


class RoutedBlockTests(unittest.TestCase):
    def test_unknown_schedule(self):
        for module in (
            build_block_selected,
            build_dense_pitch,
            build_dense_reuse,
            build_down_rows,
        ):
            with self.assertRaises(ValueError):
                module.patch_sources({}, "unknown")
        for pitch in (0, 63, 65, 1024):
            with self.assertRaises(ValueError):
                build_dense_pitch.pad({}, pitch)

    def test_pitched_rows(self):
        for pitch in build_dense_pitch.PITCHES:
            # Two threads per row. Each writes 16 values in each half.
            writes = Counter(
                (lane // 2) * pitch + (lane % 2) * 16 + half * 32 + i
                for lane in range(128)
                for half in range(2)
                for i in range(16)
            )
            expected = {row * pitch + col for row in range(64) for col in range(64)}
            self.assertEqual(set(writes), expected)
            self.assertEqual(max(writes.values()), 1)
            self.assertLess(max(writes), 64 * pitch)

    def test_down_projection_ownership(self):
        for count in range(33):
            ids = list(range(32))
            for i in range(count):
                ids[(13 * i + 31) % 32] = 99
            for pairing, rows in build_down_rows.CONFIG.values():
                writes = Counter()
                for slot, expert in enumerate(ids):
                    cohort = [j for j, x in enumerate(ids) if x == expert]
                    rank = cohort.index(slot)
                    paired = pairing and (rank ^ 1) < len(cohort)
                    for sg in range(2):
                        dest = cohort[rank ^ 1] if paired and sg else slot
                        lane_row = rank % 2 if paired else sg
                        for half in range(2):
                            for row in range(rows):
                                writes[dest, (lane_row * 2 + half) * rows + row] += 1
                self.assertEqual(len(writes), 32 * 4 * rows)
                self.assertEqual(max(writes.values()), 1)

    def test_probe_dispatches(self):
        log = (
            "MP_SHORT_GLU 2048 512 8 4\n" * 30 + "MP_SHORT_GLU 768 512 8 4\n"
            "MP_SHORT_GLU 2048 768 8 4\n"
        )
        pipeline = "loaded kernel_mul_mv_id_q4_K_f32_down_nsg=2_split=0\n"
        screen_schedules.check_block("eight", "")
        screen_schedules.check_block("glu", log)
        screen_schedules.check_block("pair4", log + pipeline)
        for mode, trace in (
            ("eight", log),
            ("glu", log + pipeline),
            ("pair4", log),
            ("selected", pipeline),
            ("selected", log + log + pipeline),
        ):
            with self.assertRaises(ValueError):
                screen_schedules.check_block(mode, trace)

    def test_matched_server_trace(self):
        from validation.gguf.glu_report import block_coverage

        heads = (
            "MP_PROMPT_HEADS 2044 2048 16 2 2051 1\nMP_PROMPT_HEADS 2048 4096 16 2 2051 1\n"
            * 11
        )
        dense = (
            "MP_DENSE_STEP 2048 12288 2044 9216\nMP_DENSE_STEP 2048 12288 2048 9216\n"
            * 30
        )
        for width in (2044, 2048):
            dense += f"MP_DENSE_STEP 2048 512 {width} 9216\n" * 4
            dense += f"MP_DENSE_STEP 2048 8192 {width} 9216\n"
            dense += f"MP_DENSE_STEP 4096 2048 {width} 9216\n"
            dense += f"MP_DENSE_STEP 4096 2048 {4 * width} 9216\n"
            dense += f"MP_DENSE_STEP 512 2048 {width} 9216\n"
            dense += f"MP_DENSE_STEP 8192 260 {width} 9216\n" * 2
        down = "MP_DOWN_STEP 512 2048 8 1\n" * 115 + "MP_DOWN_STEP 512 2048 8 0\n" * 5
        trial = heads + dense + down
        control = (
            heads + dense.replace("9216", "8192") + "MP_DOWN_STEP 512 2048 4 0\n" * 120
        )

        def check(log, candidate=True):
            return block_coverage(log, 4096, {"4": 2}, fused=candidate, server=True)

        self.assertEqual(check(trial)["down_calls"], 120)
        self.assertEqual(check(control, False)["q5_calls"], 80)
        self.assertNotIn("fused_calls", check(trial))
        for invalid in (
            trial + dense,
            trial.replace("9216", "8192"),
            trial.replace("8 1\n", "8 0\n"),
            trial + down,
            trial.replace("8 0\n", "4 0\n"),
            control,
        ):
            with self.assertRaises(ValueError):
                check(invalid)
