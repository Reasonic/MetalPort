"""Check the fused four-token route and sparse query grid."""

from collections import Counter
import unittest

from validation.gguf import (
    build_attention_index,
    build_gate_rows,
    build_glu_attention,
    build_prompt_heads,
    build_short_swiglu,
    screen_schedules,
)


class FusedGateTests(unittest.TestCase):
    def test_unknown_modes(self):
        for module in (
            build_attention_index,
            build_gate_rows,
            build_glu_attention,
            build_prompt_heads,
            build_short_swiglu,
        ):
            with self.assertRaises(ValueError):
                module.patch_sources({}, "unknown")

    def test_tail_and_fallback_coverage(self):
        main = "MP_SHORT_GLU 2048 512 8 4\n" * (49 * 64)
        tail = "MP_SHORT_GLU 768 260 8 4\n" * 49
        odd = "MP_SHORT_GLU 512 258 8 4\n" * 49
        check = screen_schedules.check_glu
        check("interleave2", main + tail)
        check("p2", main + tail + odd)
        check("paired4", main)
        check("eight", "")
        for mode, text in (
            ("eight", main),
            ("interleave2", main),
            ("interleave2", main + tail + odd),
            ("p2", main + tail),
            ("paired4", main + "MP_SHORT_GLU 2048 512 4 4\n"),
        ):
            with self.assertRaises(ValueError):
                check(mode, text)

    def test_sparse_grid_covers_each_query_once(self):
        for tile in (1, 8, 32, 64):
            for n in (33, 63, 64, 65, 255, 256, 257, 1024, 65535):
                groups = 3
                positions = Counter()
                for y in range((n + tile - 1) // tile):
                    for x in range(groups * tile):
                        q = y * tile + x % tile
                        self.assertLessEqual(q, 65535)
                        if q < n:
                            positions[x // tile, q] += 1
                self.assertEqual(len(positions), groups * n)
                self.assertEqual(max(positions.values()), 1)

    def test_joint_trace(self):
        from validation.gguf.glu_report import coverage

        short = "MP_SHORT_GLU 2048 512 8 4\n"
        heads = "MP_PROMPT_HEADS 2044 2048 16 2 2051 1\nMP_PROMPT_HEADS 2048 4096 16 2 2051 1\n"
        targets = {"4": 2}
        trial = heads * 10 + short * 119
        counts = coverage(trial, 4096, targets, fused=True, server=False)
        self.assertEqual(counts, dict(attention_calls=20, fused_calls=119))
        coverage(heads * 11, 4096, targets, fused=False, server=True)
        coverage(heads * 11 + short * 120, 4096, targets, fused=True, server=True)
        for bad in (
            trial + short,
            trial + heads,
            trial.replace("2051 1", "2051 0"),
            trial.replace(short, "", 1),
            "",
        ):
            with self.assertRaises(ValueError):
                coverage(bad, 4096, targets, fused=True, server=False)
        with self.assertRaises(ValueError):
            coverage(heads * 11 + short, 4096, targets, fused=False, server=True)
        with self.assertRaises(ValueError):
            coverage(trial, 4096, {"8": 2}, fused=True, server=False)

    def test_joint_screen_rejects_missing_rows_and_mixed_libraries(self):
        from validation.gguf.glu_report import validate_screen

        hashes = ["a", "b"]
        row = dict.fromkeys(range(17), 1.0)
        screen = dict(
            suite="short-swiglu",
            rounds=2,
            failures={},
            metal_sha256=dict(eight="a", selected="b"),
            outputs=row,
            samples_ms=dict(eight=[row, row], selected=[row, row]),
        )
        validate_screen(screen, "short-swiglu", hashes)
        for update in (
            dict(rounds=4),
            dict(failures={"selected": "changed"}),
            dict(suite="attention"),
            dict(metal_sha256=dict(eight="a", selected="c")),
            dict(samples_ms=dict(eight=[row, row], selected=[row, {}])),
        ):
            with self.assertRaises(ValueError):
                validate_screen({**screen, **update}, "short-swiglu", hashes)

    def test_causal_prompt_dispatches(self):
        log = "".join(
            f"MP_PROMPT_HEADS {q} {k} 16 2 2051 1\n" * 19
            for q, k in [
                (2048, 2048),
                (2048, 8192),
                (2048, 16384),
                (2044, 30720),
                (2048, 32768),
            ]
        )
        screen_schedules.check_causal(log)
        for bad in (
            "",
            log.replace("2044", "2048"),
            log.replace("2051 1", "2051 0", 1),
            log + log,
        ):
            with self.assertRaises(ValueError):
                screen_schedules.check_causal(bad)
